"""Qwen directions on Modal: layer 20 of 36 (same relative depth as 18 of 32), push = same share of the typical state norm as Llama. Fixed before looking at results."""
import json, modal, pathlib
app = modal.App('cse5469-prepq'); vol = modal.Volume.from_name('cse5469-probe'); H = pathlib.Path(__file__).resolve().parent
img = modal.Image.debian_slim(python_version='3.11').pip_install('numpy<2', 'scikit-learn==1.5.2', 'scipy').add_local_file(H.parent / 'common.py', '/root/common.py')
@app.function(image=img, cpu=8, memory=16000, volumes={'/out': vol}, timeout=1200)
def go(y, users, testids):
    import sys, glob, numpy as np; sys.path.insert(0, '/root'); from common import lr
    ids, X = [], []
    for f in sorted(glob.glob('/out/qwen/q?.jsonl')): ids += [json.loads(l)['id'] for l in open(f)]; X.append(np.load(f.replace('.jsonl', '_resp.npy'))[:, 20].astype(np.float32))
    X = np.concatenate(X); Y = np.array([y[i] for i in ids]); bad = {users[i] for i in testids}; tr = np.array([users[i] not in bad for i in ids]); T, yt = X[tr], Y[tr]; u = lambda v: v / np.linalg.norm(v)
    p = lr(.01).fit(T, yt); dom = u(T[yt == 1].mean(0) - T[yt == 0].mean(0)); V = {'none0': dom * 0, 'probe_plus': u(p[1].coef_[0] / p[0].scale_), 'dom_plus': dom, 'dom_minus': -dom}
    for s in range(3): q = np.random.RandomState(s).permutation(yt); V[f'shufmean_{s}'] = u(T[q == 1].mean(0) - T[q == 0].mean(0))
    return {k: v.tolist() for k, v in V.items()}, float(np.median(np.linalg.norm(T, axis=1))), int(tr.sum())
@app.local_entrypoint()
def main():
    import numpy as np
    rd = lambda f: [json.loads(l) for l in open(f, encoding='utf-8')]; P = rd(H.parent / 'prompts.jsonl'); U = {r['id']: ' '.join(m['content'] for m in r['messages'] if m['role'] == 'user').strip().lower()[:200] for r in P}
    V, n, t = go.remote({r['id']: int(not r['correct']) for r in rd(H / 'qwen_graded.jsonl')}, U, [r['id'] for r in rd(H.parent / 'steering/test.jsonl')]); size = n * 3.7694 / 10.591
    np.savez(H / 'prep_qwen.npz', size=size, **V); print('norm', n, 'push', size, 'train rows', t)
