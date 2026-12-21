"""E3: transfer to unseen API families, unseen error types, and unseen BFCL categories.

Usage: python analyze_e3.py
Every split runs the full E1 ladder (layer and C picked on a validation set carved from the
training side only) and reports each signal, the stacked gain and probe minus each baseline,
with paired bootstrap 95% CIs over test rows.

  toolset_grouped  : E1's 60/20/20 split, but groups merge near-duplicate user text AND the exact
                     offered tool set, so no tool set is in both train and test. 5 seeds.
  domain_disjoint  : leave-API-family-out. Function names map to a family ('Music_3_PlayMedia' ->
                     'Music', 'math.hypot' -> 'math'). A random set of families is held out; test
                     rows offer only held-out families, train rows offer none of them, and rows that
                     straddle are dropped. Of 300 random draws per seed, the one keeping the most rows
                     with a 15-30% test share and at least 40 wrong test rows is used. 5 seeds.
  error_type_<k>   : leave-error-type-out. Every group holding a type-k error goes to test, along with
                     20% of the other groups; test positives are only type-k errors (other wrong rows
                     are dropped from test). The training side never sees a type-k error. 5 seeds.
  category_<k>     : leave-category-out, train on non-live and test on live, and the reverse. 3 seeds
                     (the test set is fixed; seeds change only validation and stacking folds).
In-distribution references for error types come from E2's cross-fitted scores (results/e2_oof.npz).
Writes results/e3_summary.json.
"""
import os, time
from collections import Counter
import numpy as np
from joblib import Parallel, delayed
from common import load, ladder, evaluate, summarize, group_split, union_groups, jdump, HERE, fast_auc, OUTSIDE

d = load()
y = d.y
print('N', d.N, 'wrong', y.sum())
ERROR_TYPES = [k for k, _ in Counter(d.etype[y == 1]).most_common()]
g_ts = union_groups(list(d.gid), d.toolset)
print('toolset groups', len(np.unique(g_ts)), 'largest', max(Counter(g_ts).values()))
ALL_DOMS = sorted(set().union(*d.doms))


def val_from(rows, seed, frac=0.25):
    rng = np.random.RandomState(seed)
    ug = rng.permutation(np.unique(d.gid[rows])); cut = int(frac * len(ug))
    va = rows[np.isin(d.gid[rows], ug[:cut])]; tr = rows[~np.isin(d.gid[rows], ug[:cut])]
    return tr, va


def split_domain(seed):
    rng = np.random.RandomState(1000 + seed); best = None
    for _ in range(300):
        Dt = set(rng.permutation(ALL_DOMS)[:int(rng.uniform(0.1, 0.4) * len(ALL_DOMS))])
        te = np.array([i for i in range(d.N) if d.doms[i] <= Dt])
        trn = np.array([i for i in range(d.N) if not (d.doms[i] & Dt)])
        kept = len(te) + len(trn)
        if len(te) == 0 or not (0.15 <= len(te) / kept <= 0.30) or y[te].sum() < 40: continue
        if best is None or kept > best[0]: best = (kept, te, trn, len(Dt))
    _, te, trn, nd = best
    tr, va = val_from(trn, seed)
    info = {'held_out_families': nd, 'n_families': len(ALL_DOMS), 'dropped_straddling': int(d.N - len(te) - len(trn)),
            'test_categories': dict(Counter(d.cat[te])), 'train_categories': dict(Counter(d.cat[trn]))}
    return tr, va, te, info


def split_error(k, seed):
    forced = np.unique(d.gid[d.etype == k])
    rng = np.random.RandomState(2000 + seed)
    rest = rng.permutation(np.setdiff1d(np.unique(d.gid), forced)); n = len(rest)
    tr = np.where(np.isin(d.gid, rest[:int(.6 * n)]))[0]; va = np.where(np.isin(d.gid, rest[int(.6 * n):int(.8 * n)]))[0]
    te = np.where(np.isin(d.gid, np.concatenate([forced, rest[int(.8 * n):]])))[0]
    te = te[(y[te] == 0) | (d.etype[te] == k)]
    assert not np.isin(d.etype[np.concatenate([tr, va])], [k]).any()
    return tr, va, te, {'n_type_in_test': int((d.etype[te] == k).sum())}


def split_category(hold, seed):
    mask = d.live if hold == 'live' else ~d.live
    te = np.where(mask)[0]; tr, va = val_from(np.where(~mask)[0], seed)
    return tr, va, te, {}


JOBS = [('toolset_grouped', s) for s in range(5)] + [('domain_disjoint', s) for s in range(5)] + \
       [(f'category_{h}', s) for h in ('live', 'nonlive') for s in range(3)] + \
       [(f'error_type_{k}', s) for k in ERROR_TYPES for s in range(5)]


def run(name, seed):
    t = time.time()
    if name == 'toolset_grouped':
        tr, va, te = group_split(g_ts, seed); info = {}
    elif name == 'domain_disjoint':
        tr, va, te, info = split_domain(seed)
    elif name.startswith('category_'):
        tr, va, te, info = split_category(name.split('_', 1)[1], seed)
    else:
        tr, va, te, info = split_error(name.split('_', 2)[2], seed)
    pos = ('resp',) if name.startswith('error_type') else ('resp', 'prompt')
    S, meta = ladder(d, tr, va, te, seed, positions=pos)
    row = {'split': name, 'seed': seed, 'n_train': int(len(tr)), 'n_val': int(len(va)), **meta, **info, **evaluate(y[te], S, seed)}
    print(name, seed, f'{time.time() - t:.0f}s', 'n', len(te), 'wrong', int(y[te].sum()), 'probe', round(row['auroc_probe_resp'], 3),
          'tokprob', round(row['auroc_tokenprob'], 3), 'ens', round(row['auroc_outside_ens'], 3), 'gain', round(row['gain'], 3),
          [round(c, 3) for c in row['gain_ci']], flush=True)
    return row


rows = Parallel(n_jobs=3, backend='threading')(delayed(run)(n, s) for n, s in JOBS)
by = {}
for r in rows: by.setdefault(r['split'], []).append(r)
for v in by.values(): v.sort(key=lambda r: r['seed'])

ref = {}
oof_path = f'{HERE}/results/e2_oof.npz'
if os.path.exists(oof_path):
    Z = np.load(oof_path)
    for k in ERROR_TYPES:
        m = (y == 0) | (d.etype == k)
        ref[k] = {sig: float(np.mean([fast_auc(y[m], Z[f's{s}_{sig}'][m]) for s in range(5)]))
                  for sig in OUTSIDE + ['probe_resp', 'outside_ens', 'outside_plus_probe']}
        ref[k]['n_type'] = int((d.etype == k).sum())

out = {'method': __doc__, 'error_types': ERROR_TYPES,
       'summary': {k: summarize(v) for k, v in by.items()},
       'error_type_in_distribution_reference': ref,
       'per_seed': by}
jdump(out, f'{HERE}/results/e3_summary.json')
for k, sm in out['summary'].items():
    print(f'{k:32s} n={sm["n"][0]:.0f} wrong={sm["n_wrong"][0]:.0f} surf {sm["auroc_surface"][0]:.3f} minilm {sm["auroc_minilm"][0]:.3f} '
          f'tokprob {sm["auroc_tokenprob"][0]:.3f} probe {sm["auroc_probe_resp"][0]:.3f} ens {sm["auroc_outside_ens"][0]:.3f} '
          f'+probe {sm["auroc_outside_plus_probe"][0]:.3f} gain {sm["gain"][0]:+.3f}+-{sm["gain"][1]:.3f} CI>0 {sm["gain_ci_above0"]} '
          f'CI<0 {sm["gain_ci_below0"]} sel {sm["selectivity"][0]:.3f}')
for k, v in ref.items():
    print('in-dist ref', k, {a: round(b, 3) for a, b in v.items()})
