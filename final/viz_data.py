"""Real hidden states for the slide pictures: per-argument layer 18 states just before each value (Llama)."""
import json, ast, sys, numpy as np; sys.path.insert(0, '..')
from sklearn.decomposition import PCA; from sklearn.manifold import TSNE
R = json.load(open('arg_oof_strict.json')); rows = R['rows']; y = np.array([r['wrong'] for r in rows]); T = {}; off = 0; H = []
for n in ('t0', 't1'):
    h = np.load(f'trace/{n}.npy', mmap_mode='r'); H.append(h)
    for r in json.load(open(f'trace/{n}.json')): T[r['id']] = (n == 't1', r)
X = []
for r in rows:
    k, t = T[r['id']]; j = next(i for i, (a, b) in enumerate(t['offsets']) if a < r['e'] and b > r['b']); X.append(np.array(H[k][t['start'] + j, 1], np.float32))
X = np.array(X); pc = PCA(50, random_state=0).fit_transform((X - X.mean(0)) / (X.std(0) + 1e-6)); ts = TSNE(2, perplexity=40, random_state=0, init='pca').fit_transform(pc)
i = next(i for i, r in enumerate(rows) if r['id'] == 'multiple_184' and 'ingred' in r['arg'])
np.savez('viz.npz', y=y, pc=pc, ts=ts, state=X[i], i=i, live=np.array([r['id'].startswith('live') for r in rows])); print(rows[i], X.shape)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
o = {k: np.mean([np.argsort(np.argsort(s)) / len(s) for s in v], 0) for k, v in R['oof'].items() if k in ('probe_before_18', 'outside_before', 'outside', 'probe_end_18')}
f, A = plt.subplots(2, 3, figsize=(18, 11)); a = A[0, 0]; a.scatter(*ts[y == 0].T, s=5, c='#bbb'); a.scatter(*ts[y == 1].T, s=9, c='r'); a.set_title('tsne')
a = A[0, 1]; a.scatter(*pc[y == 0, :2].T, s=5, c='#bbb'); a.scatter(*pc[y == 1, :2].T, s=9, c='r')
a = A[0, 2]; z = np.array(R['oof']['probe_before_18'])[0]; a.scatter(z[y == 0], pc[y == 0, 0], s=5, c='#bbb'); a.scatter(z[y == 1], pc[y == 1, 0], s=9, c='r'); a.set_title('heldout probe x pc1')
a = A[1, 0]; s = X[i]; s = (s - X.mean(0)) / X.std(0); a.imshow(s.reshape(64, 64), cmap='RdBu_r', vmin=-3, vmax=3)
for ax, k in ((A[1, 1], 'outside_before'), (A[1, 2], 'probe_before_18')):
    v = np.array(R['oof'][k]).mean(0); [ax.hist(v[y == c], bins=50, density=True, alpha=.5, color=q) for c, q in ((0, 'gray'), (1, 'r'))]; ax.set_title(k)
f.tight_layout(); f.savefig('viz_test.png', dpi=60)
