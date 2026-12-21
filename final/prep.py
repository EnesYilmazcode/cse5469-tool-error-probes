"""Directions for the final GPU runs. All are fit on the seed-0 train split, so the 469 test prompts stay unseen."""
import sys, json, os; sys.path.insert(0, '..')
import numpy as np
from common import load, lr, layer, group_split, HERE
d = load(); y = d.y
tr, va, te = group_split(d.gid, 0)
old = np.load('../steering/direction.npy'); old = old / np.linalg.norm(old)
X = layer(d.HR, 18); 
dom = X[tr][y[tr] == 1].mean(0) - X[tr][y[tr] == 0].mean(0); dom /= np.linalg.norm(dom)
# five cross-fitted probes (last response token, layer 18) for the token-by-token trace
rng = np.random.RandomState(0); folds = np.array_split(rng.permutation(np.unique(d.gid)), 5)
W, B, fold = [], [], np.zeros(d.N, int)
for k, f in enumerate(folds):
    m = np.isin(d.gid, f); fold[m] = k
    p = lr(0.01).fit(X[~m], y[~m]); sc, c = p[0], p[1]
    W.append(c.coef_[0] / sc.scale_); B.append(c.intercept_[0] - (c.coef_[0] / sc.scale_ * sc.mean_).sum())
test = [json.loads(l)['id'] for l in open('../steering/test.jsonl', encoding='utf-8')]
assert set(test) == {d.L[i]['id'] for i in te}
std = json.load(open('../steering/metadata.json'))['train_projection_std']
np.savez('prep.npz', probe=old, dom=dom, W=np.array(W, np.float32), B=np.array(B, np.float32), std=std)
json.dump({r['id']: int(f) for r, f in zip(d.L, fold)}, open('fold.json', 'w'))
n = np.linalg.norm(X, axis=1)
print('cos(probe,dom)', old @ dom, '| push size', 32 * std, '| resid norm median', np.median(n), '| proj std dom', (X[tr] @ dom).std())
import collections
V = [json.loads(l) for l in open('../steering/validation_outputs.jsonl', encoding='utf-8')]
by = collections.defaultdict(list)
for r in V: by[r['condition']].append(r)
for k, v in by.items(): print(k, len(v), np.mean([r['correct'] for r in v]), np.mean([r['parseable'] for r in v]))
