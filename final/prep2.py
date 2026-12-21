"""Harder steering controls: on-manifold (shuffled-label mean differences), prompt-type direction, and a category-controlled error direction."""
import sys, json; sys.path.insert(0, '..')
import numpy as np
from common import load, layer, group_split
d = load(); y = d.y; tr, va, te = group_split(d.gid, 0); X = layer(d.HR, 18); u = lambda v: v / np.linalg.norm(v); T = X[tr]; yt = y[tr]; live = d.live[tr]; cat = d.cat[tr]
z = np.load('prep.npz'); dom = z['dom']; V = {}
for s in range(5):
    p = np.random.RandomState(s).permutation(yt); V[f'shufmean_{s}'] = u(T[p == 1].mean(0) - T[p == 0].mean(0))
V['live_minus_static'] = u(T[(yt == 0) & live].mean(0) - T[(yt == 0) & ~live].mean(0))
R = T.copy()
for c in np.unique(cat): R[cat == c] -= T[(cat == c) & (yt == 0)].mean(0)
wc = u(R[yt == 1].mean(0)); V['domcat_plus'] = wc; V['domcat_minus'] = -wc; V['dom_half'] = dom * .5
np.savez('prep2.npz', **V); print({k: round(float(v @ dom), 3) for k, v in V.items()}, 'norm meandiff', np.linalg.norm(T[yt == 1].mean(0) - T[yt == 0].mean(0)), 'push', 32 * float(z['std']))
print({k: round(float((T @ u(v)).std()), 3) for k, v in V.items()}, 'probe', (T @ z['probe']).std())
