import json
import boto3

client = boto3.Session(profile_name='autotable-cloud', region_name='us-east-1').client('bedrock-runtime')
body = {'prompt':'<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nReply only with 0.5.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n','max_gen_len':16,'temperature':0}
try:
    result=client.invoke_model(modelId='us.meta.llama3-1-70b-instruct-v1:0',body=json.dumps(body),contentType='application/json',accept='application/json')
    print(result['body'].read().decode())
except Exception as exc:
    print(type(exc).__name__,str(exc))
