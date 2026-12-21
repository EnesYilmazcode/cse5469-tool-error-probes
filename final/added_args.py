"""How often a push makes the model add an argument it did not write without the push (same number of calls, both parse)."""
import ast, json, collections, re
def load(*fs):
    by = collections.defaultdict(dict)
    for f in fs:
        for l in open(f, encoding='utf-8'): r = json.loads(l); by[r['condition']][r['id']] = r
    return by
def keys(s):
    try:
        t = ast.parse(re.sub(r'\btrue\b', 'True', re.sub(r'\bfalse\b', 'False', s.strip())), mode='eval').body; c = t.elts if isinstance(t, (ast.List, ast.Tuple)) else [t]; return [(ast.unparse(x.func), {k.arg for k in x.keywords}) for x in c]
    except Exception: return None
out = {}
for m, fs, base in (('llama', [f'steer{k}_outputs_graded.jsonl' for k in ('', '2', '3', '4')], 'none'), ('qwen', ['steerq_outputs_graded.jsonl'], 'none0')):
    B = load(*fs); n = B[base]; out[m] = {}
    for c in B:
        if c == base: continue
        add = rem = tot = addbroke = broke = either = low = 0
        for i in n:
            a, b = keys(n[i]['response']), keys(B[c][i]['response']); br = n[i]['correct'] and not B[c][i]['correct']; broke += br; more = B[c][i]['n_calls'] > n[i]['n_calls']
            low += br and bool(re.search(r'=\s*(true|false)\b', B[c][i]['response'])) and not re.search(r'=\s*(true|false)\b', n[i]['response'])
            x = bool(a and b and len(a) == len(b) and [q[0] for q in a] == [q[0] for q in b] and any(v[1] - u[1] for u, v in zip(a, b))); y = bool(a and b and len(a) == len(b) and [q[0] for q in a] == [q[0] for q in b] and any(u[1] - v[1] for u, v in zip(a, b)))
            tot += 1; add += x; rem += y; addbroke += br and x; either += br and (x or more)
        out[m][c] = dict(n=tot, added=100 * add / tot, dropped=100 * rem / tot, broke=int(broke), broke_added_arg=int(addbroke), broke_added_arg_or_call=int(either), broke_lowercase_bool=int(low)); print(m, c, out[m][c])
json.dump(out, open('added_args.json', 'w'), indent=1)
