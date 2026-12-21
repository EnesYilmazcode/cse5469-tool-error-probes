"""Choose a pilot steering strength using validation data only."""
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np

p=argparse.ArgumentParser(); p.add_argument('--minimum',type=int,default=80); a=p.parse_args()
root=Path(__file__).resolve().parent
records=[json.loads(x) for x in (root/'validation_outputs.jsonl').read_text(encoding='utf-8').splitlines()]
by=defaultdict(dict)
for r in records:
    if r['id'] in by[r['condition']]: raise ValueError('duplicate condition/id')
    by[r['condition']][r['id']]=r
baseline=by['none']; ids=set(baseline)
if len(ids)<a.minimum: raise ValueError('baseline incomplete')
choices=[]
for name,rr in by.items():
    if not name.startswith('probe_'): continue
    if set(rr)!=ids: raise ValueError(f'incomplete paired set: {name}')
    valid=np.mean([r['parseable'] for r in rr.values()]); base_valid=np.mean([r['parseable'] for r in baseline.values()])
    change=np.mean([rr[i]['correct']-baseline[i]['correct'] for i in ids])
    if valid>=base_valid-.05: choices.append((abs(change), -abs(next(iter(rr.values()))['strength']),name,change,valid))
if not choices: raise ValueError('no strength meets the parseability constraint')
_,_,name,change,valid=max(choices)
strength=next(iter(by[name].values()))['strength']
result={'strength':strength,'condition':name,'selection':'largest absolute paired accuracy change; parseability within 5 percentage points of baseline; ties favor smaller magnitude','validation_n':len(ids),'validation_accuracy_change':change,'validation_parseable':valid,'baseline_parseable':base_valid,'warning':'Pilot uses syntactic parseability, not full schema validity; evaluate schema validity before applying the planned Q4 decision rule.'}
(root/'selected_strength.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
