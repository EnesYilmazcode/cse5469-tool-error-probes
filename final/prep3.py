import sys; sys.path.insert(0, '..')
import numpy as np
from common import load, layer, group_split
d = load(); y = d.y; tr, va, te = group_split(d.gid, 0); T = layer(d.HR, 18)[tr]; yt, nc, et = y[tr], d.ncalls[tr], d.etype[tr]; u = lambda v: v / np.linalg.norm(v); dom = np.load('prep.npz')['dom']
one = nc == 1
V = {'multicall': u(T[(yt == 0) & (nc > 1)].mean(0) - T[(yt == 0) & one].mean(0)), 'value_only': u(T[one & (et == 'value')].mean(0) - T[one & (yt == 0)].mean(0))}
m = V['multicall']; V['dom_no_multicall'] = u(dom - (dom @ m) * m)
np.savez('prep2.npz.tmp.npz', **V); np.savez('prep3.npz', **V); print({k: round(float(v @ dom), 3) for k, v in V.items()}, (one & (et == 'value')).sum(), ((yt == 0) & (nc > 1)).sum())
