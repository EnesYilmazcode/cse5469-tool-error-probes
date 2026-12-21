"""Precompute unchanged baseline/probe folds while the independent judge runs."""
import json
from pathlib import Path
import numpy as np
import common as c

root=Path(__file__).resolve().parent
d=c.load()
for seed in range(5):
    tr,va,te=c.group_split(d.gid,seed); tv=np.r_[tr,va]; S={}; O={}
    for name,X in d.feats.items():
        C=c.fit_pick(X,d.y,tr,va)
        S[name]=c.lr(C).fit(X[tv],d.y[tv]).predict_proba(X[te])[:,1]
        O[name]=c.oof(X,d.y,tv,C,seed)
    l=c.pick_layer(d.HR,d.y,tr,va); X=c.layer(d.HR,l); C=c.fit_pick(X,d.y,tr,va)
    S['probe']=c.lr(C).fit(X[tv],d.y[tv]).predict_proba(X[te])[:,1]
    O['probe']=c.oof(X,d.y,tv,C,seed)
    names=['surface','tokenprob','minilm','probe']
    np.savez_compressed(root/f'results/judge_prepared_seed{seed}.npz',ids=np.array([r['id'] for r in d.L]),y=d.y,tr=tr,va=va,te=te,tv=tv,layer=l,train_scores=np.column_stack([O[n] for n in names]),test_scores=np.column_stack([S[n] for n in names]))
    print('prepared seed',seed,'layer',l,flush=True)
