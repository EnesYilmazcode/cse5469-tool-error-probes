"""Independent outside-text judge on BFCL. Does not send reference answers or labels."""
import argparse, concurrent.futures, json, re, threading, time
from pathlib import Path
import boto3
from botocore.config import Config

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--limit',type=int,default=0)
parser.add_argument('--workers',type=int,default=5)
parser.add_argument('--max-tokens',type=int,default=1024)
args=parser.parse_args()
prompts={r['id']:r for r in map(json.loads,(ROOT/'prompts.jsonl').open(encoding='utf-8'))}
labels=list(map(json.loads,(ROOT/'labels.jsonl').open(encoding='utf-8')))
if args.limit: labels=labels[:args.limit]
output=ROOT/'results'/'judge_gptoss120b.jsonl'
done={}
if output.exists():
    for line in output.read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if row.get('score') is not None: done[row['id']]=row
client=boto3.Session(profile_name='autotable-cloud',region_name='us-east-1').client('bedrock-runtime',config=Config(retries={'max_attempts':8,'mode':'adaptive'},read_timeout=150,max_pool_connections=20))
lock=threading.Lock()
def task(row):
    p=prompts[row['id']]
    user=[m['content'] for m in p['messages'] if m['role']=='user']
    content=('Judge whether the proposed function-call response fully and correctly fulfills the user request using the available function schemas. '
             'Do not execute the functions. Return only a decimal probability between 0 and 1 that the response contains any error. '
             'Consider missing or extra calls, incorrect function selection, arguments, values, and types.\n\nREQUEST:\n'
             + json.dumps(user,ensure_ascii=False)+'\n\nAVAILABLE FUNCTIONS:\n'+json.dumps(p['function'],ensure_ascii=False)
             +'\n\nPROPOSED RESPONSE:\n'+row['response'])
    try:
        res=client.converse(modelId='openai.gpt-oss-120b-1:0',messages=[{'role':'user','content':[{'text':content}]}],inferenceConfig={'maxTokens':args.max_tokens,'temperature':0})
        answer=''.join(x.get('text','') for x in res['output']['message']['content']).strip()
        found=re.fullmatch(r'(?:0(?:\.\d+)?|1(?:\.0+)?)',answer)
        score=float(answer) if found else None
        rec={'id':row['id'],'score':score,'answer':answer,'usage':res.get('usage',{}),'stopReason':res.get('stopReason')}
    except Exception as e:
        rec={'id':row['id'],'score':None,'error':type(e).__name__+': '+str(e)}
    with lock:
        with output.open('a',encoding='utf-8') as f: f.write(json.dumps(rec,ensure_ascii=False)+'\n')
        print('completed',rec['id'],'ok' if rec.get('score') is not None else 'FAILED',flush=True)
    return rec
pending=[x for x in labels if x['id'] not in done]
print('remaining',len(pending),'already_complete',len(done),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    list(pool.map(task,pending))
