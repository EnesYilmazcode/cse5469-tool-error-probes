"""E1 follow-ups: 20 split seeds instead of 5, and the ensemble gain split into live and non-live test rows.

Usage: python analyze_e1_extra.py [n_seeds]
Seeds 0-4 use the same splits as analyze_e1.py, so their numbers should reproduce e1_results.json.
Writes results/e1_extra_summary.json.
"""
import sys, time
import numpy as np
from joblib import Parallel, delayed
from common import load, ladder, evaluate, summarize, group_split, jdump, HERE

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 20
d = load()
print('N', d.N, 'wrong', d.y.sum())


def run(seed):
    t = time.time()
    tr, va, te = group_split(d.gid, seed)
    S, meta = ladder(d, tr, va, te, seed)
    row = {'seed': seed, **meta, **evaluate(d.y[te], S, seed)}
    for tag, mask in (('live', d.live[te]), ('nonlive', ~d.live[te])):
        sub = {k: v[mask] for k, v in S.items()}
        r = evaluate(d.y[te][mask], sub, seed, keys=['outside_ens', 'outside_plus_probe', 'probe_resp', 'tokenprob', 'surface', 'minilm'])
        row.update({f'{tag}_{k}': v for k, v in r.items() if k in ('n', 'n_wrong', 'gain', 'gain_ci', 'auroc_outside_ens', 'auroc_outside_plus_probe', 'auroc_probe_resp', 'auroc_tokenprob')})
    print(seed, f'{time.time() - t:.0f}s', 'gain', round(row['gain'], 3), row['gain_ci'], 'live', round(row['live_gain'], 3), 'nonlive', round(row['nonlive_gain'], 3), flush=True)
    return row


rows = Parallel(n_jobs=4, backend='threading')(delayed(run)(s) for s in range(NS))
rows.sort(key=lambda r: r['seed'])
summ = summarize(rows)
summ['first5'] = summarize(rows[:5])
summ['note'] = 'Seeds 0-4 are the E1 splits. Live/non-live gains are the same test predictions restricted to those rows.'
jdump({'per_seed': rows, 'summary': summ}, f'{HERE}/results/e1_extra_summary.json')
for k in ('auroc_outside_ens', 'auroc_outside_plus_probe', 'gain', 'live_gain', 'nonlive_gain', 'auroc_probe_resp', 'auroc_tokenprob'):
    print(k, summ[k])
for k in ('gain_ci_above0', 'live_gain_ci_above0', 'nonlive_gain_ci_above0', 'nonlive_gain_ci_inside_pm0.02'):
    print(k, summ[k])
