import sys, json; sys.path.insert(0, '..')
import numpy as np
from headline import pooled
R = json.load(open('arg_oof.json')); rows = R['rows']; y = np.array([r['wrong'] for r in rows]); g = np.array([r['g'] for r in rows]); S = {k: [np.array(v) for v in o] for k, o in R['oof'].items()}
out = {'n_args': len(y), 'wrong': int(y.sum()), 'calls': len({r['id'] for r in rows}), 'auroc': {k: pooled(y, S, None, k, g, n=1000) for k in S}}
for a, b in (('outside', 'outside+probe'), ('outside_before', 'outside_before+probe'), ('confidence', 'probe_end_18'), ('entropy_before', 'probe_before_18')): out[f'{b} - {a}'] = pooled(y, S, a, b, g, n=1000)
# localization: calls with exactly one wrong argument and two or more arguments
by = {}
for i, r in enumerate(rows): by.setdefault(r['id'], []).append(i)
loc = [np.array(v) for v in by.values() if len(v) > 1 and rows[v[0]]['only'] and y[v].sum() == 1]; rng = np.random.RandomState(0); bt = rng.randint(0, len(loc), (3000, len(loc)))
hit = {k: np.mean([[float(y[v][np.argmax(S[k][s][v])]) for v in loc] for s in range(5)], 0) for k in S}; ch = np.array([1 / len(v) for v in loc])
out['localization'] = {'n_calls': len(loc), 'mean_args': float(np.mean([len(v) for v in loc])), 'chance': float(ch.mean()), **{k: [h.mean(), *np.percentile(h[bt].mean(1), [2.5, 97.5])] for k, h in hit.items()}}
for a, b in (('outside', 'outside+probe'), ('confidence', 'probe_end_18'), ('outside_before', 'outside_before+probe')): d = hit[b] - hit[a]; out['localization'][f'{b} - {a}'] = [d.mean(), *np.percentile(d[bt].mean(1), [2.5, 97.5])]
json.dump(out, open('arg_stats.json', 'w'), indent=1, default=float)
for k, v in out['auroc'].items(): print(f'{k:24s}', *[round(x, 3) for x in v], '| loc', *[round(x, 3) for x in out['localization'][k]])
print({k: [round(float(x), 3) for x in v] for k, v in out.items() if ' - ' in k}); print({k: v for k, v in out['localization'].items() if k in ('n_calls', 'mean_args', 'chance') or ' - ' in k}, out['n_args'], out['wrong'], out['calls'])
