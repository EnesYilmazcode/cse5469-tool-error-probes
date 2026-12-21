import json, re
src = open('../grade.py', encoding='utf-8').read(); exec(src[src.index('def bucket'):src.index('out, n_wrong')])
R = [json.loads(l) for l in open('qwen_graded.jsonl', encoding='utf-8')]
for r in R: r['error_type'] = None if r['correct'] else ('malformed' if str(r['checker_error']).startswith('malformed') else bucket(r['checker_error']))
P = [json.loads(l)['id'] for l in open('../prompts.jsonl', encoding='utf-8')]; o = {p: k for k, p in enumerate(P)}; R.sort(key=lambda r: o[r['id']])
open('qwen_graded.jsonl', 'w', encoding='utf-8').write(''.join(json.dumps(r) + '\n' for r in R)); from collections import Counter; print(Counter(r['error_type'] for r in R if not r['correct']), Counter(r['id'].rsplit('_', 1)[0] for r in R if not r['correct']))
