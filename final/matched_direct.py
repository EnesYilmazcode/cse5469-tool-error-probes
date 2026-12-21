"""Matched pairs, fair version: does the probe add to token confidence ALONE? Two ways: a stack fit on non-pair rows, and a conditional logit on pair differences."""
import sys, json; sys.path.insert(0, '..')
import numpy as np
from scipy.special import logit, expit
from sklearn.linear_model import LogisticRegression
from headline import pooled
L = [json.loads(l) for l in open('../labels.jsonl', encoding='utf-8')]; y = np.array([int(not r['correct']) for r in L])
z = np.load('../results/e2_oof.npz'); lg = lambda v: logit(np.clip(v, 1e-6, 1 - 1e-6)); out = {}
for k, pairs in json.load(open('../results/e2_summary.json'))['pairs'].items():
    ix = np.array([i for p in pairs for i in p]); cl = np.repeat(np.arange(len(pairs)), 2); rest = np.setdiff1d(np.arange(len(y)), ix); S = {'conf': [], 'conf+probe': []}; W = []; acc = []
    for s in range(5):
        C, Q = lg(z[f's{s}_tokenprob']), lg(z[f's{s}_probe_resp']); X = np.column_stack([C, Q])
        m = LogisticRegression(max_iter=1000).fit(X[rest], y[rest]); S['conf'].append(C[ix]); S['conf+probe'].append(X[ix] @ m.coef_[0])
        D = np.array([X[i] - X[j] for i, j in pairs]); D = D / D.std(0); n = len(D)
        def fit(D, cols, l2=1e-2):
            w = np.zeros(len(cols))
            for _ in range(50):
                p = expit(-(D[:, cols] @ w)); g = D[:, cols].T @ p - l2 * w; H = (D[:, cols].T * (p * (1 - p))) @ D[:, cols] + l2 * np.eye(len(cols)); w += np.linalg.solve(H, g)
            return w
        W.append(fit(D, [0, 1]))
        cv = lambda cols: np.mean([np.mean(D[t][:, cols] @ fit(np.delete(D, t, 0), cols) > 0) for t in np.array_split(np.random.RandomState(s).permutation(n), 10)])
        acc.append([cv([0]), cv([1]), cv([0, 1])])
        if s == 0:
            r = np.random.RandomState(0); B = np.array([fit(D[r.randint(0, n, n)], [0, 1]) for _ in range(2000)])
    out[k] = {'n': len(pairs), 'auroc_conf': pooled(y[ix], S, None, 'conf', cl), 'auroc_conf+probe': pooled(y[ix], S, None, 'conf+probe', cl), 'gain_over_conf': pooled(y[ix], S, 'conf', 'conf+probe', cl),
              'cond_logit_weights_conf_probe': np.mean(W, 0).tolist(), 'cond_logit_probe_ci_seed0': np.percentile(B[:, 1], [2.5, 97.5]).tolist(), 'cond_logit_conf_ci_seed0': np.percentile(B[:, 0], [2.5, 97.5]).tolist(), 'pair_acc_conf_probe_both': np.mean(acc, 0).tolist()}
a = np.arange(len(y)); json.dump(out, open('matched_direct.json', 'w'), indent=1); print(json.dumps(out, indent=1))
