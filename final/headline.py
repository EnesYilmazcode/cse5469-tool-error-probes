"""Pooled statistics on the cross-fitted Llama scores (E2 file): one CI per claim, plus operating points and blind spots."""
import sys, json; sys.path.insert(0, '..')
import numpy as np
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from common import fast_auc
def pooled(y, S, a, b, cl, n=2000, seed=0):
    """mean over split seeds of AUROC(b)-AUROC(a); CI resamples clusters and keeps all seeds paired"""
    rng = np.random.RandomState(seed); cu, inv = np.unique(cl, return_inverse=True); mem = [np.where(inv == k)[0] for k in range(len(cu))]
    f = lambda i: np.mean([(fast_auc(y[i], S[b][s][i]) if b else 0) - (fast_auc(y[i], S[a][s][i]) if a else 0) for s in range(len(S[b or a]))])
    v = [f(np.concatenate([mem[k] for k in rng.randint(0, len(cu), len(cu))])) for _ in range(n)]
    return [float(f(np.arange(len(y)))), *map(float, np.percentile(v, [2.5, 97.5]))]
def recall_at(y, s, fpr): return float((s[y == 1] > np.quantile(s[y == 0], 1 - fpr)).mean())
def operating(y, S, names, cl, n=1000):
    out = {}; rng = np.random.RandomState(1); cu, inv = np.unique(cl, return_inverse=True); mem = [np.where(inv == k)[0] for k in range(len(cu))]; bs = [np.concatenate([mem[k] for k in rng.randint(0, len(cu), len(cu))]) for _ in range(n)]
    for fp in (.05, .10, .20):
        R = {k: [np.mean([recall_at(y[i], s[i], fp) for s in S[k]]) for i in [np.arange(len(y))] + bs] for k in names}
        out[str(fp)] = {k: R[k][0] for k in names}; d = np.array(R[names[-1]]) - np.array(R[names[-2]]); out[str(fp)]['diff'] = [d[0], *np.percentile(d[1:], [2.5, 97.5])]
    return out
if __name__ == '__main__':
    P = {json.loads(l)['id']: json.loads(l) for l in open('../prompts.jsonl', encoding='utf-8')}; L = [json.loads(l) for l in open('../labels.jsonl', encoding='utf-8')]
    y = np.array([int(not r['correct']) for r in L]); g = {}; gid = np.array([g.setdefault(' '.join(x['content'] for x in P[r['id']]['messages'] if x['role'] == 'user').strip().lower()[:200], len(g)) for r in L])
    z = np.load('../results/e2_oof.npz'); names = ['surface', 'minilm', 'tokenprob', 'probe_prompt', 'probe_resp', 'shuffled_resp', 'outside_ens', 'outside_plus_probe']; S = {k: [z[f's{s}_{k}'] for s in range(5)] for k in names}
    R = {'auroc': {k: pooled(y, S, None, k, gid) for k in names}, 'gain_all': pooled(y, S, 'outside_ens', 'outside_plus_probe', gid), 'probe_vs_conf_all': pooled(y, S, 'tokenprob', 'probe_resp', gid)}
    pr = json.load(open('../results/e2_summary.json'))['pairs']
    for k in ('toolset', 'category'):
        ix = np.array([i for p in pr[k] for i in p]); cl = np.repeat(np.arange(len(pr[k])), 2); Z = {q: [v[ix] for v in S[q]] for q in names}
        R[f'matched_{k}'] = {'n_pairs': len(pr[k]), 'gain': pooled(y[ix], Z, 'outside_ens', 'outside_plus_probe', cl), 'probe_vs_conf': pooled(y[ix], Z, 'tokenprob', 'probe_resp', cl), **{q: pooled(y[ix], Z, None, q, cl) for q in names}}
    R['operating'] = operating(y, S, ['tokenprob', 'outside_ens', 'outside_plus_probe'], gid)
    # blind spot: calls the confidence detector rates in the safest half
    B = []
    for s in range(5):
        m = S['tokenprob'][s] < np.median(S['tokenprob'][s]); B.append([m.sum(), y[m].sum(), fast_auc(y[m], S['tokenprob'][s][m]), fast_auc(y[m], S['surface'][s][m]), fast_auc(y[m], S['probe_resp'][s][m])])
    R['confident_half'] = dict(zip(['n', 'wrong', 'conf', 'surface', 'probe'], np.mean(B, 0)))
    r2 = []
    for s in range(5):
        A = np.column_stack([logit(np.clip(S[k][s], 1e-6, 1 - 1e-6)) for k in ('surface', 'minilm', 'tokenprob')] + [np.ones(len(y))]); t = logit(np.clip(S['probe_resp'][s], 1e-6, 1 - 1e-6)); res = t - A @ np.linalg.lstsq(A, t, rcond=None)[0]; r2.append([1 - res.var() / t.var(), fast_auc(y, res)])
    R['probe_r2_from_outside'], R['probe_residual_auroc'] = map(float, np.mean(r2, 0)); R['n_wrong'] = int(y.sum())
    json.dump(R, open('headline.json', 'w'), indent=1, default=float); print(json.dumps(R, indent=1, default=float))
