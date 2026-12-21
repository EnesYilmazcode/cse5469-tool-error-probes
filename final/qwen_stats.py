"""Qwen3-8B: pooled cross-fitted stats and the fair matched test, same code as Llama."""
import sys, json; sys.path.insert(0, '..')
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from common import nargs
from headline import pooled, operating
R = [x for x in json.load(open('qwen_results.json')) if x['kind'] == 'cross']; G = {r['id']: r for r in map(json.loads, open('qwen_graded.jsonl', encoding='utf-8'))}; P = {r['id']: r for r in map(json.loads, open('../prompts.jsonl', encoding='utf-8'))}
L = [G[i] for i in R[0]['ids']]; y = np.array([int(not r['correct']) for r in L]); g = {}; gid = np.array([g.setdefault(' '.join(x['content'] for x in P[r['id']]['messages'] if x['role'] == 'user').strip().lower()[:200], len(g)) for r in L])
S = {k: [np.array(x['oof'][k]) for x in R] for k in R[0]['oof']}; out = {'n': len(y), 'wrong': int(y.sum()), 'auroc': {k: pooled(y, S, None, k, gid) for k in S}, 'gain_all': pooled(y, S, 'outside_ens', 'outside_plus_probe', gid), 'probe_vs_conf': pooled(y, S, 'tokenprob', 'probe_resp', gid), 'operating': operating(y, S, ['tokenprob', 'outside_ens', 'outside_plus_probe'], gid)}
na = [nargs(r['response']) for r in L]; nt = [r['feats']['n_tokens'] for r in L]; fm = [(r['response'].strip().startswith('['), r['response'].strip().endswith(']'), b) for r, (_, b) in zip(L, na)]; tools = [tuple(sorted(f['name'] for f in P[r['id']]['function'])) for r in L]; cat = [P[r['id']]['category'] for r in L]
lg = lambda v: logit(np.clip(v, 1e-6, 1 - 1e-6))
for name, K in (('toolset', tools), ('category', cat)):
    used, pairs = set(), []
    for i in np.where(y == 1)[0]:
        c = [j for j in np.where(y == 0)[0] if j not in used and K[j] == K[i] and L[j]['n_calls'] == L[i]['n_calls'] and na[j][0] == na[i][0] and fm[j] == fm[i] and abs(nt[j] - nt[i]) <= max(2, .2 * nt[i])]
        if c: j = min(c, key=lambda j: (abs(nt[j] - nt[i]), j)); used.add(j); pairs.append((i, j))
    ix = np.array([i for p in pairs for i in p]); cl = np.repeat(np.arange(len(pairs)), 2); rest = np.setdiff1d(np.arange(len(y)), ix); Z = {k: [v[ix] for v in S[k]] for k in S}; Z['conf+probe'] = []
    for s in range(5):
        X = np.column_stack([lg(S['tokenprob'][s]), lg(S['probe_resp'][s])]); m = LogisticRegression(max_iter=1000).fit(X[rest], y[rest]); Z['conf+probe'].append(X[ix] @ m.coef_[0])
    out[name] = {'n_pairs': len(pairs), **{k: pooled(y[ix], Z, None, k, cl) for k in ('surface', 'tokenprob', 'probe_resp', 'outside_ens', 'outside_plus_probe', 'conf+probe')}, 'probe_vs_conf': pooled(y[ix], Z, 'tokenprob', 'probe_resp', cl), 'gain_over_conf': pooled(y[ix], Z, 'tokenprob', 'conf+probe', cl), 'gain_ens': pooled(y[ix], Z, 'outside_ens', 'outside_plus_probe', cl)}
json.dump(out, open('qwen_stats.json', 'w'), indent=1, default=float); r = lambda o: {k: r(v) for k, v in o.items()} if isinstance(o, dict) else ([round(float(x), 3) for x in o] if isinstance(o, list) else o); print(json.dumps(r(out)))
