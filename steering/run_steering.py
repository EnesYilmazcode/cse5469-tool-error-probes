"""GPU steering pilot, with disjoint strength selection and held-out evaluation.

Run in the existing BFCL environment: python run_steering.py validation.jsonl out.jsonl
Generations are saved incrementally. Strengths are selected on validation only.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from bfcl_eval.model_handler.utils import default_decode_ast_prompting
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.constants.enums import Language

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('split', choices=['validation','test'])
parser.add_argument('--limit', type=int, default=80)
parser.add_argument('--batch', type=int, default=4)
args=parser.parse_args()
meta=json.loads((HERE/'metadata.json').read_text())
rows=[json.loads(x) for x in (HERE/f'{args.split}.jsonl').read_text(encoding='utf-8').splitlines()]
# Selection depends on ID hash, never on outcomes; same rows across conditions.
rows=sorted(rows,key=lambda r:hashlib.sha256(r['id'].encode()).digest())[:args.limit]
v=np.load(HERE/'direction.npy'); v=v/np.linalg.norm(v)
if args.split == 'validation':
    settings=[('none',0.,None)]+[(f'probe_{x:+g}',x,v) for x in [-128.,-32.,-8.,-4.,-2.,-1.,1.,2.,4.,8.,32.,128.]]
else:
    selected=json.loads((HERE/'selected_strength.json').read_text())['strength']
    settings=[('none',0.,None),('probe',selected,v)]
    for seed in range(5):
        r=np.random.RandomState(seed).normal(size=v.shape); r=r/np.linalg.norm(r)
        settings.append((f'random_{seed}',selected,r))
out=HERE/f'{args.split}_outputs.jsonl'
done=set()
if out.exists():
    for line in out.read_text(encoding='utf-8').splitlines():
        r=json.loads(line); done.add((r['condition'],r['id']))
tok=AutoTokenizer.from_pretrained('unsloth/Llama-3.1-8B-Instruct'); tok.pad_token=tok.eos_token; tok.padding_side='left'
model=AutoModelForCausalLM.from_pretrained('unsloth/Llama-3.1-8B-Instruct',torch_dtype=torch.bfloat16,device_map='cuda').eval()
stops=[tok.eos_token_id,tok.convert_tokens_to_ids('<|eot_id|>'),tok.convert_tokens_to_ids('<|eom_id|>')]
def grade(p,response):
    try:
        decoded=default_decode_ast_prompting(response)
        if not isinstance(decoded,list) or not decoded: return False,False,'empty'
        result=ast_checker(p['function'],decoded,p['ground_truth'],Language.PYTHON,p['category'],'meta-llama_Llama-3.1-8B-Instruct')
        return bool(result['valid']),True,result.get('error_type')
    except Exception as e: return False,False,type(e).__name__
for label,strength,vec in settings:
    handle=None
    if vec is not None:
        delta=torch.tensor(vec*strength*meta['train_projection_std'],device='cuda',dtype=torch.bfloat16)
        def steer(module,inputs,output):
            h=output[0] if isinstance(output,tuple) else output
            h=h.clone(); h[:,-1,:]+=delta
            return (h,)+output[1:] if isinstance(output,tuple) else h
        handle=model.model.layers[meta['block_index']].register_forward_hook(steer)
    pending=[r for r in rows if (label,r['id']) not in done]
    pending.sort(key=lambda r:len(str(r['messages'])))
    for start in range(0,len(pending),args.batch):
        batch=pending[start:start+args.batch]
        texts=[tok.apply_chat_template(p['messages'],tokenize=False,add_generation_prompt=True) for p in batch]
        enc=tok(texts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        try:
            with torch.inference_mode(): gen=model.generate(**enc,max_new_tokens=384,do_sample=False,temperature=None,top_p=None,eos_token_id=stops,pad_token_id=tok.eos_token_id)
            responses=tok.batch_decode(gen[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise RuntimeError('GPU out of memory; restart with --batch 1; completed rows are retained')
        with out.open('a',encoding='utf-8') as f:
            for p,response in zip(batch,responses):
                correct,parseable,error=grade(p,response)
                f.write(json.dumps({'id':p['id'],'condition':label,'strength':strength,'correct':correct,'parseable':parseable,'error':error,'response':response})+'\n')
        print(args.split,label,min(start+len(batch),len(pending)),'/',len(pending),flush=True)
    if handle: handle.remove()
