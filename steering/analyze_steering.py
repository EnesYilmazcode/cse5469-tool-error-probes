"""Paired held-out pilot analysis, including independent schema checks."""
import ast, collections, json
from pathlib import Path
import jsonschema
import numpy as np

root=Path(__file__).resolve().parent
prompts={p['id']:p for p in map(json.loads,(root/'test.jsonl').open(encoding='utf-8'))}
rows=list(map(json.loads,(root/'test_outputs.jsonl').open(encoding='utf-8')))
by=collections.defaultdict(dict)
for r in rows:
    if r['id'] in by[r['condition']]: raise ValueError('duplicate result')
    by[r['condition']][r['id']]=r
conditions=['none','probe']+[f'random_{i}' for i in range(5)]
if any(k not in by for k in conditions): raise ValueError('missing condition')
ids=sorted(by['none'])
if len(ids)!=80 or any(set(by[k])!=set(ids) for k in conditions): raise ValueError('incomplete or unpaired results')

def normalize_schema(obj):
    if isinstance(obj,list): return [normalize_schema(x) for x in obj]
    if not isinstance(obj,dict): return obj
    out={k:normalize_schema(v) for k,v in obj.items()}
    if isinstance(out.get('type'),str):
        out['type']={'dict':'object','list':'array','int':'integer','float':'number','bool':'boolean','str':'string'}.get(out['type'],out['type'])
        if out['type'] not in {'object','array','integer','number','boolean','string','null'}: out.pop('type')
    return out

def schema_valid(pid,response):
    try:
        expr=ast.parse(response.strip(),mode='eval').body
        calls=expr.elts if isinstance(expr,(ast.List,ast.Tuple)) else [expr]
        if not calls: return False
        funcs={f['name']:f for f in prompts[pid]['function']}
        for call in calls:
            if not isinstance(call,ast.Call) or call.args or any(k.arg is None for k in call.keywords): return False
            name=ast.unparse(call.func)
            if name not in funcs: return False
            kwargs={k.arg:ast.literal_eval(k.value) for k in call.keywords}
            if len(kwargs)!=len(call.keywords): return False
            schema=normalize_schema(funcs[name]['parameters']); schema['type']='object'; schema['additionalProperties']=False
            jsonschema.Draft7Validator.check_schema(schema)
            if not jsonschema.Draft7Validator(schema).is_valid(kwargs): return False
        return True
    except Exception:
        return False

correct={k:np.array([bool(by[k][i]['correct']) for i in ids],dtype=float) for k in conditions}
rng=np.random.RandomState(101); boot=rng.randint(0,len(ids),size=(5000,len(ids)))
out={'n':len(ids),'conditions':{},'selected_validation':json.loads((root/'selected_strength.json').read_text())}
for k in conditions:
    validity=np.array([schema_valid(i,by[k][i]['response']) for i in ids])
    out['conditions'][k]={'accuracy':float(correct[k].mean()),'parseable_rate':float(np.mean([by[k][i]['parseable'] for i in ids])),
                           'schema_valid_rate':float(validity.mean()),'changed_response_rate':float(np.mean([by[k][i]['response']!=by['none'][i]['response'] for i in ids]))}
diff=correct['probe']-np.mean([correct[f'random_{i}'] for i in range(5)],axis=0)
out['probe_minus_average_random_accuracy']=float(diff.mean())
out['probe_minus_average_random_95ci']=[float(x) for x in np.percentile(diff[boot].mean(axis=1),[2.5,97.5])]
out['schema_check_note']='Literal Python calls using named arguments, offered function names, and normalized parameter schemas; conservative approximation, not BFCL full semantic grading.'
(root/'steering_summary.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps(out,indent=2))
