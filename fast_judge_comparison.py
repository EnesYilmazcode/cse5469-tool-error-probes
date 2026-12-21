"""Compare judge and probe using precomputed, grouped outer splits."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common as c
root=Path(__file__).resolve().parent
judge={}
for line in (root/'results/judge_gptoss120b.jsonl').read_text(encoding='utf-8').splitlines():
    row=json.loads(line)
    if row.get('score') is not None: judge[row['id']]=row['score']
out=[]
for seed in range(5):
    z=np.load(root/f'results/judge_prepared_seed{seed}.npz')
    missing=[str(i) for i in z['ids'] if str(i) not in judge]
    if missing: raise SystemExit(f'Judge incomplete: {len(missing)} records missing')
    X=np.array([[judge[str(i)]] for i in z['ids']],dtype=np.float32)
    y=z['y']; tr=z['tr']; va=z['va']; te=z['te']; tv=z['tv']
    C=c.fit_pick(X,y,tr,va)
    js=c.lr(C).fit(X[tv],y[tv]).predict_proba(X[te])[:,1]
    jo=c.oof(X,y,tv,C,seed)
    a=z['train_scores']; b=z['test_scores']
    def ensemble(train,test):
        return LogisticRegression(max_iter=1000).fit(train,y[tv]).predict_proba(test)[:,1]
    base=ensemble(a[:,:3],b[:,:3])
    with_judge=ensemble(np.column_stack((a[:,:3],jo)),np.column_stack((b[:,:3],js)))
    with_probe=ensemble(np.column_stack((a[:,:3],jo,a[:,3])),np.column_stack((b[:,:3],js,b[:,3])))
    yt=y[te]
    rec={'seed':seed,'n_test':len(te),'n_wrong':int(yt.sum()),'layer':int(z['layer']),
       'auroc_judge':roc_auc_score(yt,js),'auroc_probe':roc_auc_score(yt,b[:,3]),
       'auroc_outside':roc_auc_score(yt,base),'auroc_outside_judge':roc_auc_score(yt,with_judge),
       'auroc_outside_judge_probe':roc_auc_score(yt,with_probe),
       'judge_gain':roc_auc_score(yt,with_judge)-roc_auc_score(yt,base),
       'probe_gain_after_judge':roc_auc_score(yt,with_probe)-roc_auc_score(yt,with_judge),
       'probe_gain_after_judge_ci':c.boot_diff(yt,with_judge,with_probe,seed=seed)}
    out.append(rec); print(json.dumps(rec),flush=True)
    (root/'results/judge_comparison.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
