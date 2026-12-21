import boto3
client=boto3.Session(profile_name='autotable-cloud',region_name='us-east-1').client('bedrock-runtime')
try:
    result=client.converse(modelId='openai.gpt-oss-120b-1:0',messages=[{'role':'user','content':[{'text':'Reply only: 0.5'}]}],inferenceConfig={'maxTokens':64,'temperature':0})
    print(result['output']['message']['content'])
except Exception as exc:
    print(type(exc).__name__,str(exc))
