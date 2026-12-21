"""Grade any responses with BFCL's checker, and label every single argument of the saved Llama responses.
An argument is wrong if BFCL rejects the call when all the OTHER arguments are set to accepted values."""
import json, sys, modal
app = modal.App('cse5469-grade')
img = modal.Image.debian_slim(python_version='3.11').apt_install('git').pip_install('bfcl-eval', 'soundfile')
@app.function(image=img, cpu=4, memory=8000, timeout=1800)
def run(prompts, jobs, argrows):
    import ast
    from bfcl_eval.model_handler.utils import default_decode_ast_prompting as dec
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    from bfcl_eval.constants.enums import Language
    M = 'meta-llama_Llama-3.1-8B-Instruct'
    def grade(p, resp):
        try:
            d = dec(resp)
            if not isinstance(d, list) or not d: raise ValueError('empty')
            r = ast_checker(p['function'], d, p['ground_truth'], Language.PYTHON, p['category'], M)
            return bool(r['valid']), (None if r['valid'] else r.get('error_type')), len(d), str(r.get('error'))[:300]
        except Exception as e: return False, 'malformed:' + type(e).__name__, 0, str(e)[:200]
    graded = [{**{k: j[k] for k in j if k != 'response'}, 'response': j['response'], **dict(zip(('correct', 'checker_error', 'n_calls', 'detail'), grade(prompts[j['id']], j['response'])))} for j in jobs]
    OMIT = object()
    def real(v):  # one accepted concrete value
        if isinstance(v, dict):
            o = {k: pick(x) for k, x in v.items()}; return {k: x for k, x in o.items() if x is not OMIT}
        if isinstance(v, list): return [real(x) for x in v]
        return v
    def pick(acc):
        if not isinstance(acc, list): return real(acc)
        for a in acc:
            if a != '': return real(a)
        return OMIT
    args, skipped = [], {}
    def skip(why): skipped[why] = skipped.get(why, 0) + 1
    for j in argrows:
        p = prompts[j['id']]; gt = p['ground_truth']
        try: d = dec(j['response'])
        except Exception: skip('unparseable'); continue
        if len(gt) != 1 or len(d) != 1: skip('not a single call'); continue
        (gn, ga), = gt[0].items(); (n, a), = d[0].items()
        if n != gn: skip('wrong function'); continue
        base = {k: pick(v) for k, v in ga.items()}; base = {k: v for k, v in base.items() if v is not OMIT}
        ok = lambda kw: bool(ast_checker(p['function'], [{n: kw}], gt, Language.PYTHON, p['category'], M)['valid'])
        try:
            if not ok(base): skip('gold call rejected'); continue
            lab = {}
            for k, v in a.items(): lab[k] = ok({**base, k: v})
            args.append({'id': j['id'], 'args': lab, 'missing': [k for k in base if k not in a and not ok({x: y for x, y in base.items() if x != k})], 'whole': ok(a)})
        except Exception as e: skip('error ' + type(e).__name__)
    return graded, args, skipped
@app.local_entrypoint()
def main(mode: str, labels: str = '../labels.jsonl', out: str = 'arg_labels.json'):
    import pathlib
    h = pathlib.Path('.').resolve(); rd = lambda f: [json.loads(l) for l in open(f, encoding='utf-8')]
    P = {r['id']: {k: r[k] for k in ('function', 'ground_truth', 'category')} for r in rd(h.parent / 'prompts.jsonl')}
    L = rd(labels)
    if mode == 'args':
        g, a, s = run.remote(P, [{'id': r['id'], 'response': r['response']} for r in L], [{'id': r['id'], 'response': r['response']} for r in L])
        old = {r['id']: r['correct'] for r in L}
        print('label agreement with saved labels', sum(old[x['id']] == x['correct'] for x in g), '/', len(g)); print(len(a), 'single calls', s)
        bad = sum(x['whole'] != (all(x['args'].values()) and not x['missing']) for x in a); print('arg labels inconsistent with whole-call label:', bad)
        json.dump(a, open(out, 'w')); json.dump({x['id']: x['detail'] for x in g}, open(out.replace('arg_labels', 'checker_detail'), 'w'))
    else:
        g, _, _ = run.remote(P, rd(mode), [])
        open(mode.replace('.jsonl', '_graded.jsonl'), 'w', encoding='utf-8').write(''.join(json.dumps(x) + '\n' for x in g)); print(len(g), sum(not x['correct'] for x in g), 'wrong')
