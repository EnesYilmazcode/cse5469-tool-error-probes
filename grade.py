"""Label each generated response right/wrong with BFCL's AST checker and tag the error type.
Usage: python grade.py prompts.jsonl out_dir labels.jsonl
"""
import glob, json, sys
from bfcl_eval.model_handler.utils import default_decode_ast_prompting
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.constants.enums import Language

prompts = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1], encoding='utf-8')}
gens = {}
for f in sorted(glob.glob(f'{sys.argv[2]}/c*.jsonl')):
    for l in open(f, encoding='utf-8'):
        r = json.loads(l)
        gens[r['id']] = r

# Plan error types: function choice, argument count, value, type, missing/extra calls (+ malformed).
def bucket(et):
    et = et or ''
    if 'cannot_find_match' in et: return 'no_matching_call'  # parallel: some expected call had no match
    if 'wrong_func_name' in et or 'cannot_find' in et or 'func_name' in et: return 'function_choice'
    if 'missing_required' in et or 'unexpected_param' in et or 'missing_optional' in et: return 'argument_count'
    if 'type_error' in et or 'wrong_type' in et: return 'type'
    if 'value_error' in et or 'string' in et or 'list' in et or 'dict' in et: return 'value'
    if 'wrong_count' in et or 'parallel' in et or 'multiple' in et: return 'missing_or_extra_call'
    return 'other:' + et

out, n_wrong = [], 0
for pid, p in prompts.items():
    g = gens.get(pid)
    if g is None or g.get('skipped_oom'):
        continue
    rec = {'id': pid, 'category': p['category'], 'response': g['response'], 'feats': g['feats']}
    try:
        dec = default_decode_ast_prompting(g['response'])
        if not isinstance(dec, list) or not dec:
            raise ValueError('empty decode')
        res = ast_checker(p['function'], dec, p['ground_truth'], Language.PYTHON, p['category'], 'meta-llama_Llama-3.1-8B-Instruct')
        rec['correct'] = bool(res['valid'])
        rec['checker_error'] = None if res['valid'] else res.get('error_type')
        rec['n_calls'] = len(dec)
    except Exception as e:
        rec['correct'] = False
        rec['checker_error'] = 'malformed:' + type(e).__name__
        rec['n_calls'] = 0
    rec['error_type'] = None if rec['correct'] else ('malformed' if str(rec['checker_error']).startswith('malformed') else bucket(rec['checker_error']))
    n_wrong += not rec['correct']
    out.append(rec)

with open(sys.argv[3], 'w', encoding='utf-8') as f:
    for r in out:
        f.write(json.dumps(r) + '\n')
from collections import Counter
print(len(out), 'graded;', n_wrong, 'wrong', f'({n_wrong/len(out):.1%})')
print(Counter(r['category'] for r in out if not r['correct']))
print(Counter(r['error_type'] for r in out if not r['correct']))
print(Counter(r['checker_error'] for r in out if not r['correct']).most_common(15))
