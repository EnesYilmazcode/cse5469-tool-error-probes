"""Prepare the seed-0 response probe and disjoint validation/test prompts for steering."""
import glob, json, os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
prompts = {r['id']: r for r in map(json.loads, (ROOT/'prompts.jsonl').open(encoding='utf-8'))}
labels = list(map(json.loads, (ROOT/'labels.jsonl').open(encoding='utf-8')))
ids, states = [], []
for f in sorted(glob.glob(str(ROOT/'out/c*.jsonl'))):
    rows = list(map(json.loads, open(f, encoding='utf-8')))
    h = np.load(f.replace('.jsonl', '_resp.npy'), mmap_mode='r')
    ids.extend(r['id'] for r in rows)
    states.append(np.asarray(h[:, 18, :], dtype=np.float32))
pos = {x:i for i,x in enumerate(ids)}
labels = [r for r in labels if r['id'] in pos]
X = np.concatenate(states)[[pos[r['id']] for r in labels]]
y = np.array([not r['correct'] for r in labels], dtype=int)
groups = {}
gid = np.array([groups.setdefault(' '.join(m['content'] for m in prompts[r['id']]['messages'] if m['role']=='user').strip().lower()[:200], len(groups)) for r in labels])
ug = np.random.RandomState(0).permutation(np.unique(gid))
a,b = int(.6*len(ug)),int(.8*len(ug))
tr,va,te = (np.flatnonzero(np.isin(gid, g)) for g in (ug[:a],ug[a:b],ug[b:]))
def fit(c, idx):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)).fit(X[idx],y[idx])
scores = {c:roc_auc_score(y[va],fit(c,tr).predict_proba(X[va])[:,1]) for c in (.001,.01,.1,1.)}
c = max(scores,key=scores.get)
model = fit(c,np.r_[tr,va]); scaler,lr = model.steps[0][1],model.steps[1][1]
direction = lr.coef_[0] / scaler.scale_
direction = direction / np.linalg.norm(direction)
out=ROOT/'steering'; out.mkdir(exist_ok=True)
np.save(out/'direction.npy',direction.astype('float32'))
for name,ix in [('validation',va),('test',te)]:
    with (out/f'{name}.jsonl').open('w',encoding='utf-8') as f:
        for i in ix: f.write(json.dumps(prompts[labels[i]['id']])+'\n')
meta={'seed':0,'layer_hidden_state':18,'block_index':17,'regularization_C':c,'validation_auc_by_C':scores,'n_train':len(tr),'n_validation':len(va),'n_test':len(te),'direction_sign':'higher probe score predicts incorrect','direction_norm':float(np.linalg.norm(direction)), 'train_projection_std':float(np.std(X[tr] @ direction))}
(out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps(meta),flush=True)
