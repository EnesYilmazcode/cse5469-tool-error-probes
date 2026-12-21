"""Slide pictures from real hidden states. No text in the images; labels are added in PowerPoint."""
import json, sys, numpy as np; sys.path.insert(0, '..')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
G, Rd, B, K = '#2CA02C', '#E02020', '#1F4FD8', '#111'; V = np.load('viz.npz'); y, pc, ts = V['y'], V['pc'], V['ts']; R = json.load(open('arg_oof_strict.json')); O = {k: np.array(v) for k, v in R['oof'].items()}; i0 = int(V['i']); info = {}
def canvas(w, h): f = plt.figure(figsize=(w, h)); a = f.add_axes([0, 0, 1, 1]); a.axis('off'); return f, a
def save(f, n): f.savefig(f'figs/v_{n}.png', dpi=250, facecolor='white'); plt.close(f)
def cloud(a, P, y, s=15):
    a.scatter(*P[y == 0].T, s=s, c=G, alpha=.38, lw=0); a.scatter(*P[y == 1].T, s=s * 1.9, c=Rd, alpha=.92, ec='white', lw=.4)
f, a = canvas(12.1, 5.6); P = ts @ np.array([[0, 1], [1, 0]]); cloud(a, P * [1.7, 1], y, 17); a.set_xlim(-143, 143); a.set_ylim(-84, 84); save(f, 'map')
z = O['probe_before_18'][0]; f, a = canvas(8.2, 5.3); P = np.column_stack([z, pc[:, 0]]); cloud(a, P, y, 17); thr = np.quantile(z[y == 0], .9); a.plot([thr] * 2, [-31, 54], color=K, lw=3); a.set_xlim(-8.6, 3.4); a.set_ylim(-31, 54); save(f, 'probe'); info.update(caught=float((z[y == 1] > thr).mean()), falarm=float((z[y == 0] > thr).mean()), thr=float(thr), pasta=[float((z[i0] + 8.6) / 12), float((54 - pc[i0, 0]) / 85)])
s = V['state']; s = s / np.abs(s)[np.argsort(np.abs(s))[-60]]; f, a = canvas(4, 4); a.imshow(s.reshape(64, 64), cmap=matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#0B2A86', B, '#FFFFFF', '#F28A8A', Rd]), vmin=-.75, vmax=.75, interpolation='nearest'); save(f, 'state')
for n, k in (('h_out0', 'outside_before'), ('h_in0', 'probe_before_18'), ('h_out1', 'outside'), ('h_in1', 'probe_end_18')):
    v = O[k].mean(0); q = np.argsort(np.argsort(v)); v = np.clip(v, *np.quantile(v, [.002, .998])); x = np.linspace(v.min() - .3, v.max() + .3, 400); f, a = canvas(5.6, 2.1)
    for c, col in ((0, G), (1, Rd)): d = gaussian_kde(v[y == c], .25)(x); a.fill_between(x, d, color=col, alpha=.5, lw=0); a.plot(x, d, color=col, lw=3)
    a.axhline(0, color=K, lw=1.5); a.set_xlim(x[0], x[-1]); a.set_ylim(-.005, None); save(f, n)
# steering plane: whole-call states of the 469 held-out prompts, axes = probe direction and the rest of the average difference
from common import load
import glob
ids, X = [], []
for fn in sorted(glob.glob('../out/c0??.jsonl')): ids += [json.loads(l)['id'] for l in open(fn, encoding='utf-8')]; X.append(np.load(fn.replace('.jsonl', '_resp.npy'), mmap_mode='r')[:, 18].astype(np.float32))
X = np.concatenate(X); L = {json.loads(l)['id']: json.loads(l) for l in open('../labels.jsonl', encoding='utf-8')}; te = {json.loads(l)['id'] for l in open('../steering/test.jsonl', encoding='utf-8')}; m = [j for j, q in enumerate(ids) if q in te and q in L]; X = X[m]; yy = np.array([not L[ids[j]]['correct'] for j in m]).astype(int)
Z = np.load('prep.npz'); p, d = Z['probe'] / np.linalg.norm(Z['probe']), Z['dom'] / np.linalg.norm(Z['dom']); e = d - (d @ p) * p; e /= np.linalg.norm(e); P = np.column_stack([X @ p, X @ e]); P -= np.median(P, 0)
info.update(n=len(m), cos=float(p @ d), sd=P.std(0).tolist()); f, a = canvas(7.2, 5.3); cloud(a, P, yy, 34); c = np.zeros(2); L_ = 3.7694
for v, col in (((1, 0), B), ((p @ d, np.sqrt(1 - (p @ d) ** 2)), Rd)): a.annotate('', xy=np.array(v) * L_, xytext=(0, 0), arrowprops=dict(arrowstyle='-|>,head_width=.55,head_length=1', color=col if col == B else K, lw=6, shrinkA=0, shrinkB=0))
a.set_aspect('equal'); a.set_xlim(-3.2, 5.3); a.set_ylim(-2.75, 3.9); save(f, 'steer'); print(json.dumps(info)); json.dump(info, open('viz_info.json', 'w'))
