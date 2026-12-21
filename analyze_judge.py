"""Compare the outside ensemble with and without a held-out text judge and probe."""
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
d=c.load(); missing=[r['id'] for r in d.L if r['id'] not in judge]
if missing: raise SystemExit(f'Judge incomplete: {len(missing)} rows missing')
d.feats['judge']=np.array([[judge[r['id']]] for r in d.L],dtype=np.float32)
out=[]
for seed in range(5):
    tr,va,te=c.group_split(d.gid,seed); tv=np.r_[tr,va]; S={}; O={}
    for name,X in d.feats.items():
        C=c.fit_pick(X,d.y,tr,va)
        S[name]=c.lr(C).fit(X[tv],d.y[tv]).predict_proba(X[te])[:,1]
        O[name]=c.oof(X,d.y,tv,C,seed)
    l=c.pick_layer(d.HR,d.y,tr,va); X=c.layer(d.HR,l)
    C=c.fit_pick(X,d.y,tr,va)
    S['probe']=c.lr(C).fit(X[tv],d.y[tv]).predict_proba(X[te])[:,1]
    O['probe']=c.oof(X,d.y,tv,C,seed)
    def ensemble(names):
        a=np.column_stack([O[k] for k in names]); b=np.column_stack([S[k] for k in names])
        return LogisticRegression(max_iter=1000).fit(a,d.y[tv]).predict_proba(b)[:,1]
    outside=['surface','tokenprob','minilm']
    base=ensemble(outside); plusjudge=ensemble(outside+['judge']); plusprobe=ensemble(outside+['judge','probe'])
    y=d.y[te]
    record={'seed':seed,'n_test':len(te),'n_wrong':int(y.sum()),'layer':int(l),
            'auroc_judge':roc_auc_score(y,S['judge']),'auroc_probe':roc_auc_score(y,S['probe']),
            'auroc_outside':roc_auc_score(y,base),'auroc_outside_judge':roc_auc_score(y,plusjudge),
            'auroc_outside_judge_probe':roc_auc_score(y,plusprobe),
            'judge_gain':roc_auc_score(y,plusjudge)-roc_auc_score(y,base),
            'probe_gain_after_judge':roc_auc_score(y,plusprobe)-roc_auc_score(y,plusjudge),
            'probe_gain_after_judge_ci':c.boot_diff(y,plusjudge,plusprobe,seed=seed)}
    out.append(record); print(json.dumps(record),flush=True)
    (root/'results/judge_comparison.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
