import json, collections, numpy as np
R = [json.loads(l) for l in open('steer_outputs_graded.jsonl', encoding='utf-8')]; by = collections.defaultdict(dict)
for r in R: by[r['condition']][r['id']] = r
ids = sorted(by['none']); pilot = {json.loads(l)['id'] for l in open('../steering/test_outputs.jsonl', encoding='utf-8')}
C = {k: np.array([by[k][i]['correct'] for i in ids], float) for k in by}; rnd = np.mean([C[f'random_{s}'] for s in range(5)], 0); rng = np.random.RandomState(0); bt = rng.randint(0, len(ids), (5000, len(ids))); ci = lambda d: [100 * d.mean(), *np.percentile(100 * d[bt].mean(1), [2.5, 97.5])]
out = {'n': len(ids), 'acc': {k: 100 * v.mean() for k, v in C.items()}, 'random_mean': 100 * rnd.mean(), 'vs_none': {}, 'vs_random': {}, 'changed': {}, 'fixed_broken': {}, 'unseen_only_vs_random': {}}
new = np.array([i not in pilot for i in ids]); out['n_unseen'] = int(new.sum())
for k in C:
    if k == 'none': continue
    out['vs_none'][k] = ci(C[k] - C['none']); out['changed'][k] = 100 * np.mean([by[k][i]['response'] != by['none'][i]['response'] for i in ids]); out['fixed_broken'][k] = [int(((C[k] == 1) & (C['none'] == 0)).sum()), int(((C[k] == 0) & (C['none'] == 1)).sum())]
    if not k.startswith('random'): out['vs_random'][k] = ci(C[k] - rnd); d = (C[k] - rnd)[new]; b = rng.randint(0, len(d), (5000, len(d))); out['unseen_only_vs_random'][k] = [100 * d.mean(), *np.percentile(100 * d[b].mean(1), [2.5, 97.5])]
out['probe_minus_vs_plus'] = ci(C['probe_minus'] - C['probe_plus']); out['dom_minus_vs_plus'] = ci(C['dom_minus'] - C['dom_plus']); out['random_vs_none'] = ci(rnd - C['none'])
L = {json.loads(l)['id']: json.loads(l) for l in open('../labels.jsonl', encoding='utf-8')}; out['none_agrees_with_E1_label'] = 100 * np.mean([L[i]['correct'] == by['none'][i]['correct'] for i in ids])
out['malformed'] = {k: 100 * np.mean([str(by[k][i]['checker_error']).startswith('malformed') for i in ids]) for k in by}
json.dump(out, open('steer_stats.json', 'w'), indent=1); print(json.dumps(out, indent=1))
