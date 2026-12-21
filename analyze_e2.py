"""E2: matched wrong/correct pairs and the shuffled-label control.

Usage: python analyze_e2.py
Every row gets an out-of-fold score: per seed, groups (near-duplicate user text, as in E1) are cut
into 5 folds, and each fold is scored by the full E1 ladder trained on the other 4 (60/20/20
train/val/test overall; layer and C chosen on validation). The matched set is then read off these
scores, so classifiers are trained on ordinary data and tested on pairs where surface cues agree.

Matching, 1:1 greedy, each correct response used once:
  strict : same offered tool set (exact sorted names), same call count, same argument count,
           same format (leading '[', trailing ']', parses as Python), response length within
           max(2 tokens, 20%); nearest length wins.
  relaxed: same as strict but same BFCL category instead of the same tool set (more pairs).
CIs resample whole pairs. Writes results/e2_summary.json and results/e2_oof.npz.
"""
import time
from collections import Counter
import numpy as np
from joblib import Parallel, delayed
from common import load, ladder, evaluate, summarize, jdump, HERE, SIGNALS, fast_auc, boot_diff

d = load()
y = d.y
print('N', d.N, 'wrong', y.sum())


def match(key):
    used, pairs = set(), []
    K = d.toolset if key == 'toolset' else list(d.cat)
    for i in np.where(y == 1)[0]:
        c = [j for j in np.where(y == 0)[0] if j not in used and K[j] == K[i] and d.ncalls[j] == d.ncalls[i]
             and d.nargs[j] == d.nargs[i] and d.fmt[j] == d.fmt[i] and abs(d.ntok[j] - d.ntok[i]) <= max(2, 0.2 * d.ntok[i])]
        if c:
            j = min(c, key=lambda j: (abs(d.ntok[j] - d.ntok[i]), j)); used.add(j); pairs.append((int(i), int(j)))
    return pairs


PAIRS = {k: match(k) for k in ('toolset', 'category')}
for k, p in PAIRS.items():
    print(k, 'pairs', len(p), Counter(d.etype[i] for i, _ in p))


def crossfit_job(seed, k):
    rng = np.random.RandomState(seed)
    ug = rng.permutation(np.unique(d.gid)); folds = np.array_split(ug, 5)
    te = np.where(np.isin(d.gid, folds[k]))[0]
    rest = rng.permutation(np.concatenate([folds[j] for j in range(5) if j != k]))
    cut = int(0.75 * len(rest))
    tr = np.where(np.isin(d.gid, rest[:cut]))[0]; va = np.where(np.isin(d.gid, rest[cut:]))[0]
    t = time.time()
    S, meta = ladder(d, tr, va, te, seed * 10 + k)
    print('seed', seed, 'fold', k, f'{time.time() - t:.0f}s', meta, flush=True)
    return seed, k, te, S, meta


jobs = Parallel(n_jobs=3, backend='threading')(delayed(crossfit_job)(s, k) for s in range(5) for k in range(5))
OOF = {s: {sig: np.full(d.N, np.nan) for sig in SIGNALS} for s in range(5)}
layers = []
for s, k, te, S, meta in jobs:
    for sig in SIGNALS: OOF[s][sig][te] = S[sig]
    layers.append(meta)
np.savez_compressed(f'{HERE}/results/e2_oof.npz', **{f's{s}_{sig}': OOF[s][sig] for s in range(5) for sig in SIGNALS})


def pair_acc(pairs, s):
    w = np.array([s[i] for i, _ in pairs]); c = np.array([s[j] for _, j in pairs])
    return float(np.mean((w > c) + 0.5 * (w == c)))


def on_pairs(pairs, s_dict, seed):
    rows = np.array([i for p in pairs for i in p]); cl = np.repeat(np.arange(len(pairs)), 2)
    sub = {k: v[rows] for k, v in s_dict.items()}
    r = evaluate(y[rows], sub, seed, clusters=cl)
    for k in SIGNALS: r[f'pairacc_{k}'] = pair_acc(pairs, s_dict[k])
    return r


per_seed = {'all_rows': [], 'strict': [], 'relaxed': []}
per_type = {}
for s in range(5):
    per_seed['all_rows'].append({'seed': s, **evaluate(y, OOF[s], s)})
    per_seed['strict'].append({'seed': s, **on_pairs(PAIRS['toolset'], OOF[s], s)})
    per_seed['relaxed'].append({'seed': s, **on_pairs(PAIRS['category'], OOF[s], s)})
    for et, cnt in Counter(d.etype[i] for i, _ in PAIRS['category']).items():
        if cnt < 10: continue
        pp = [p for p in PAIRS['category'] if d.etype[p[0]] == et]
        per_type.setdefault(et, []).append({'seed': s, **on_pairs(pp, OOF[s], s)})


def balance(pairs):
    w = [i for i, _ in pairs]; c = [j for _, j in pairs]
    ulen = d.X_surf[:, 0]
    return {f: [float(np.mean(v[w])), float(np.mean(v[c]))] for f, v in
            (('resp_tokens', d.ntok), ('n_args', d.nargs), ('n_calls', d.ncalls), ('user_chars', ulen), ('n_tools', d.X_surf[:, 2]),
             ('live', d.live.astype(float)), ('tokenprob_lp_mean', d.X_prob[:, 1]))}


out = {
    'method': __doc__,
    'n_pairs': {k: len(v) for k, v in PAIRS.items()},
    'pair_error_types': {k: dict(Counter(d.etype[i] for i, _ in v)) for k, v in PAIRS.items()},
    'pair_categories': {k: dict(Counter(d.cat[i] for i, _ in v)) for k, v in PAIRS.items()},
    'balance_wrong_vs_correct': {k: balance(v) for k, v in PAIRS.items()},
    'unmatched_wrong_error_types': dict(Counter(d.etype[i] for i in np.where(y == 1)[0] if i not in {p[0] for p in PAIRS['category']})),
    'layers_chosen': dict(Counter(m['layer_resp'] for m in layers)),
    'summary': {k: summarize(v) for k, v in per_seed.items()},
    'summary_by_error_type_relaxed': {k: summarize(v) for k, v in per_type.items()},
    'per_seed': per_seed,
    'pairs': PAIRS,
}
jdump(out, f'{HERE}/results/e2_summary.json')
for tier in ('all_rows', 'strict', 'relaxed'):
    sm = out['summary'][tier]
    print(f'== {tier}: n={sm["n"][0]:.0f}')
    for k in ('surface', 'tokenprob', 'minilm', 'probe_resp', 'probe_prompt', 'shuffled_resp', 'outside_ens', 'outside_plus_probe'):
        print(f'  auroc_{k:20s} {sm["auroc_" + k][0]:.3f} +- {sm["auroc_" + k][1]:.3f}')
    for k in ('gain', 'probe_minus_tokenprob', 'probe_minus_outside_ens', 'selectivity'):
        print(f'  {k:28s} {sm[k][0]:+.3f} +- {sm[k][1]:.3f}  CI>0 {sm[k + "_ci_above0"]}  CI<0 {sm[k + "_ci_below0"]}  in+-.02 {sm[k + "_ci_inside_pm0.02"]}')
for et, sm in out['summary_by_error_type_relaxed'].items():
    print(et, 'n_pairs', sm['n'][0] / 2, 'probe', round(sm['auroc_probe_resp'][0], 3), 'tokenprob', round(sm['auroc_tokenprob'][0], 3), 'gain', round(sm['gain'][0], 3))
