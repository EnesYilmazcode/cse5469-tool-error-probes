"""Build BFCL v4 prompts in BFCL's own prompting format (system prompt lists the functions)."""
import copy, json, os, sys
from bfcl_eval.model_handler.utils import system_prompt_pre_processing_chat_model

DATA = os.path.join(os.path.dirname(__import__('bfcl_eval').__file__), 'data')
CATS = ['simple_python', 'multiple', 'parallel', 'parallel_multiple',
        'live_simple', 'live_multiple', 'live_parallel', 'live_parallel_multiple']

def load(p):
    with open(p, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

out = []
for c in CATS:
    qs = load(f'{DATA}/BFCL_v4_{c}.json')
    ans = {a['id']: a['ground_truth'] for a in load(f'{DATA}/possible_answer/BFCL_v4_{c}.json')}
    for q in qs:
        msgs = copy.deepcopy(q['question'][0])
        msgs = system_prompt_pre_processing_chat_model(msgs, q['function'], q['id'])
        out.append({'id': q['id'], 'category': c, 'messages': msgs,
                    'function': q['function'], 'ground_truth': ans[q['id']]})
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(out), 'prompts')
