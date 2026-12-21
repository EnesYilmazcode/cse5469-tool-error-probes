"""Same question at every strictness: does the probe add to token confidence alone? Cross-fitted two-score stack, all calls, both models."""
import sys, json; sys.path.insert(0, '..')
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from headline import pooled
lg = lambda v: logit(np.clip(v, 1e-6, 1 - 1e-6)); P = {r['id']: r for r in map(json.loads, open('../prompts.jsonl', encoding='utf-8'))}
def run(L, C, Q):
    y = np.array([int(not r['correct']) for r in L]); g = {}; gid = np.array([g.setdefault(' '.join(x['content'] for x in P[r['id']]['messages'] if x['role'] == 'user').strip().lower()[:200], len(g)) for r in L]); S = {'c': [], 'cq': []}
    for s in range(5):
        X = np.column_stack([lg(C[s]), lg(Q[s])]); o = np.zeros(len(y))
        for f in np.array_split(np.random.RandomState(s).permutation(np.unique(gid)), 5): m = np.isin(gid, f); o[m] = LogisticRegression(max_iter=1000).fit(X[~m], y[~m]).decision_function(X[m])
        S['c'].append(X[:, 0]); S['cq'].append(o)
    return {'conf': pooled(y, S, None, 'c', gid), 'conf+probe': pooled(y, S, None, 'cq', gid), 'gain_over_conf': pooled(y, S, 'c', 'cq', gid)}
z = np.load('../results/e2_oof.npz'); A = run([json.loads(l) for l in open('../labels.jsonl', encoding='utf-8')], [z[f's{s}_tokenprob'] for s in range(5)], [z[f's{s}_probe_resp'] for s in range(5)])
R = [x for x in json.load(open('qwen_results.json')) if x['kind'] == 'cross']; G = {r['id']: r for r in map(json.loads, open('qwen_graded.jsonl', encoding='utf-8'))}
B = run([G[i] for i in R[0]['ids']], [np.array(x['oof']['tokenprob']) for x in R], [np.array(x['oof']['probe_resp']) for x in R]); json.dump({'llama': A, 'qwen': B}, open('conf_stack.json', 'w'), indent=1); print(A, B)
