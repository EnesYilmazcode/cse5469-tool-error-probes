"""CPU analyses on Modal. args: per-argument probes (E5). qwen: the whole E1/E2/E3 ladder on Qwen3-8B (E6)."""
import json, modal, pathlib
app = modal.App('cse5469-analysis')
vol = modal.Volume.from_name('cse5469-probe')
H = pathlib.Path(__file__).resolve().parent
img = (modal.Image.debian_slim(python_version='3.11').pip_install('numpy<2', 'scikit-learn==1.5.2', 'scipy', 'joblib', 'sentence-transformers==3.3.1', 'transformers==4.46.3', 'torch==2.5.1')
       .env({'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'})
       .add_local_file(H.parent / 'common.py', '/root/common.py').add_local_file(H.parent / 'prompts.jsonl', '/root/prompts.jsonl').add_local_file(H.parent / 'labels.jsonl', '/root/labels.jsonl')
       .add_local_file(H / 'arg_labels.json', '/root/arg_labels.json'))
big = dict(image=img, cpu=32, memory=48000, timeout=5400, volumes={'/out': vol})

@app.function(**big)
def args(strict: bool = False, mats=('t0', 't1'), resp=None, lab=None):
    import sys, ast, re, numpy as np; sys.path.insert(0, '/root')
    from common import lr, fast_auc, boot_diff
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from joblib import Parallel, delayed
    rd = lambda f: [json.loads(l) for l in open(f, encoding='utf-8')]
    P = {r['id']: r for r in rd('/root/prompts.jsonl')}; L = {r['id']: r for r in (resp or rd('/root/labels.jsonl'))}; A = {a['id']: a for a in (lab or json.load(open('/root/arg_labels.json')))}
    T, off = {}, 0; HS = []
    for n in mats:
        h = np.load(f'/out/trace/{n}.npy'); HS.append(h)
        for r in json.load(open(f'/out/trace/{n}.json')): T[r['id']] = {**r, 'start': r['start'] + off}
        off += len(h)
    HS = np.concatenate(HS); g = {}; rows = []; drop = 0
    for i, a in A.items():
        t = T[i]; resp = L[i]['response']; p = P[i]; user = ' '.join(m['content'] for m in p['messages'] if m['role'] == 'user')
        gi = g.setdefault(user.strip().lower()[:200], len(g))
        try:
            s = resp.lstrip(); lead = len(resp) - len(s); tr = ast.parse(s.rstrip(), mode='eval').body; c = tr.elts[0] if isinstance(tr, (ast.List, ast.Tuple)) else tr
        except Exception: drop += 1; continue
        lines = s.split('\n'); fn = next(f for f in p['function'] if f['name'] in (ast.unparse(c.func),)) if any(f['name'] == ast.unparse(c.func) for f in p['function']) else None
        if fn is None: drop += 1; continue
        def pos(ln, col): return lead + sum(len(x) + 1 for x in lines[:ln - 1]) + len(lines[ln - 1].encode()[:col].decode())
        lp, en = np.array(t['lp']), np.array(t['ent'])
        for k, kwd in enumerate(c.keywords):
            if kwd.arg not in a['args']: continue
            b, e = pos(kwd.value.lineno, kwd.value.col_offset), pos(kwd.value.end_lineno, kwd.value.end_col_offset)
            tk = [j for j, (x, y) in enumerate(t['offsets']) if x < e and y > b]
            if not tk: continue
            sch = fn['parameters']['properties'].get(kwd.arg, {}); txt = resp[b:e]; bare = txt.strip('\'"').lower()
            isin = bare in user.lower(); dflt = 'default' in sch and str(sch['default']).lower() == bare
            rows.append(dict(id=i, fn=fn['name'], tb=f"REQUEST: {user[-600:]}\nFUNCTION: {fn['name']}\nARGUMENT: {kwd.arg}: {sch.get('description', '')}", txt=txt, g=gi, arg=kwd.arg, k=k, n=len(c.keywords), b=b, e=e, wrong=int(not a['args'][kwd.arg]), only=sum(not v for v in a['args'].values()) == 1 and not a['missing'],
                surf=[k, len(c.keywords), len(txt), len(tk), isin, dflt, kwd.arg in fn['parameters'].get('required', []), 'enum' in sch, str(sch.get('type')) == 'string', str(sch.get('type')) in ('integer', 'float'), str(sch.get('type')) == 'boolean',
                      str(sch.get('type')) in ('array', 'dict'), 'default' in sch, len(sch.get('description', '')), len(p['function']), len(user), p['category'].startswith('live'), any(x.isdigit() for x in txt)],
                conf=[lp[tk].min(), lp[tk].mean(), lp[tk].sum(), en[tk].max(), en[tk].mean(), lp[tk[0]], en[tk[0]]], conf0=[en[tk[0]]],
                end=t['start'] + tk[-1] + 1, pre=t['start'] + tk[0]))
    y = np.array([r['wrong'] for r in rows]); gid = np.array([r['g'] for r in rows]); print(len(rows), 'args', y.sum(), 'wrong; dropped calls', drop)
    fnid = {}; fg = np.array([fnid.setdefault(r['fn'], len(fnid)) for r in rows])
    if strict:
        from common import union_groups
        gid = union_groups(gid, fg)
        print('function-disjoint groups', len(np.unique(gid)), 'largest', np.bincount(gid).max())
    surf0 = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    X = {'surface': np.array([r['surf'] for r in rows], float), 'confidence': np.array([r['conf'] for r in rows]), 'surface_before': np.array([r['surf'] for r in rows], float)[:, surf0], 'entropy_before': np.array([r['conf0'] for r in rows])}
    for li, l in enumerate((12, 18, 24)):
        X[f'probe_end_{l}'] = HS[[r['end'] for r in rows], li].astype(np.float32); X[f'probe_before_{l}'] = HS[[r['pre'] for r in rows], li].astype(np.float32)
    if strict:
        from sentence_transformers import SentenceTransformer
        mm = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); X = {k: v for k, v in X.items() if not k.endswith(('_12', '_24'))}
        X['text_before'] = mm.encode([r['tb'] for r in rows], batch_size=64).astype(np.float32); X['text'] = mm.encode([r['tb'] + '\nVALUE: ' + r['txt'] for r in rows], batch_size=64).astype(np.float32)
    C = {k: (0.001 if k.startswith('probe') else 0.01 if k.startswith('text') else 0.1) for k in X}  # fixed in advance, no tuning on these labels
    STACK = {'outside': ['surface', 'confidence'], 'outside+probe': ['surface', 'confidence', 'probe_end_18'], 'outside_before': ['surface_before', 'entropy_before'], 'outside_before+probe': ['surface_before', 'entropy_before', 'probe_before_18']}
    if strict: STACK = {k: ((['text_before'] if 'before' in k else ['text']) + v) for k, v in STACK.items()}
    def job(seed, f):
        ug = np.random.RandomState(seed).permutation(np.unique(gid)); folds = np.array_split(ug, 5); te = np.isin(gid, folds[f]); tr = np.where(~te)[0]; te = np.where(te)[0]
        inner = np.array_split(np.random.RandomState(seed + 99).permutation(np.unique(gid[tr])), 5); S, O = {}, {}
        for k, x in X.items():
            S[k] = lr(C[k]).fit(x[tr], y[tr]).decision_function(x[te]); o = np.zeros(len(tr))
            for q in inner:
                m = np.isin(gid[tr], q); o[m] = lr(C[k]).fit(x[tr[~m]], y[tr[~m]]).decision_function(x[tr[m]])
            O[k] = o
        for k, p_ in STACK.items(): S[k] = LogisticRegression(max_iter=1000).fit(np.column_stack([O[q] for q in p_]), y[tr]).decision_function(np.column_stack([S[q] for q in p_]))
        ys = np.random.RandomState(7 + seed).permutation(y[tr]); S['shuffled'] = lr(0.001).fit(X['probe_end_18'][tr], ys).decision_function(X['probe_end_18'][te])
        return seed, te, S
    R = Parallel(n_jobs=8)(delayed(job)(s, f) for s in range(5) for f in range(5)); keys = list(R[0][2]); OOF = {k: np.zeros((5, len(y))) for k in keys}
    for s, te, S in R:
        for k in keys: OOF[k][s, te] = S[k]
    return {'gid': gid.tolist(), 'rows': [{k: v for k, v in r.items() if k not in ('tb', 'surf', 'conf', 'conf0', 'end', 'pre')} for r in rows], 'isin': [bool(r['surf'][4]) for r in rows], 'oof': {k: v.tolist() for k, v in OOF.items()}}

def setup_qwen(graded):
    import os, glob, shutil, numpy as np
    os.makedirs('/tmp/q/out', exist_ok=True); os.makedirs('/tmp/q/results', exist_ok=True); shutil.copy('/root/prompts.jsonl', '/tmp/q/prompts.jsonl')
    open('/tmp/q/labels.jsonl', 'w', encoding='utf-8').write(''.join(json.dumps(r) + '\n' for r in graded))
    for k, f in enumerate(sorted(glob.glob('/out/qwen/q?.jsonl'))):
        shutil.copy(f, f'/tmp/q/out/c{k}.jsonl')
        for w in ('prompt', 'resp'): shutil.copy(f.replace('.jsonl', f'_{w}.npy'), f'/tmp/q/out/c{k}_{w}.npy')

@app.function(**big)
def embed(graded):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    P = {json.loads(l)['id']: json.loads(l) for l in open('/root/prompts.jsonl', encoding='utf-8')}; texts = []
    for r in graded:
        p = P[r['id']]; user = ' '.join(x['content'] for x in p['messages'] if x['role'] == 'user')
        texts.append(f"REQUEST: {user}\nTOOLS: {json.dumps([{k: f[k] for k in ('name', 'parameters')} for f in p['function']])[:1500]}\nRESPONSE: {r['response']}")
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').encode(texts, batch_size=64).astype(np.float32).tolist()

@app.function(**{**big, 'cpu': 8, 'max_containers': 12})
def qwen_seed(graded, emb, kind, seed):
    import sys, numpy as np; sys.path.insert(0, '/root'); import common as c
    setup_qwen(graded); np.save('/tmp/q/results/minilm.npy', np.array(emb, np.float32)); c.LAYERS = list(range(0, 37, 2)); d = c.load('/tmp/q')
    if kind == 'cross':
        rng = np.random.RandomState(seed); ug = rng.permutation(np.unique(d.gid)); folds = np.array_split(ug, 5); O = {}
        for k in range(5):
            te = np.where(np.isin(d.gid, folds[k]))[0]; rest = rng.permutation(np.concatenate([folds[j] for j in range(5) if j != k])); cut = int(.75 * len(rest))
            S, m = c.ladder(d, np.where(np.isin(d.gid, rest[:cut]))[0], np.where(np.isin(d.gid, rest[cut:]))[0], te, seed * 10 + k)
            for s, v in S.items(): O.setdefault(s, np.zeros(d.N))[te] = v
        return {'kind': kind, 'seed': seed, 'oof': {k: v.tolist() for k, v in O.items()}, 'ids': [r['id'] for r in d.L]}
    gid = d.gid if kind == 'random' else c.union_groups(d.gid, d.toolset); tr, va, te = c.group_split(gid, seed); S, m = c.ladder(d, tr, va, te, seed)
    return {'kind': kind, 'seed': seed, **m, **c.evaluate(d.y[te], S, seed)}

@app.local_entrypoint()
def main(what: str):
    if what == 'args': json.dump(args.remote(), open(H / 'arg_oof.json', 'w')); return
    if what == 'args_strict': json.dump(args.remote(True), open(H / 'arg_oof_strict.json', 'w')); return
    if what == 'args_qwen': json.dump(args.remote(True, ('qw0', 'qw1'), [json.loads(l) for l in open(H / 'qwen_graded.jsonl', encoding='utf-8')], json.load(open(H / 'arg_labels_qwen.json'))), open(H / 'arg_oof_qwen.json', 'w')); return
    G = [json.loads(l) for l in open(H / 'qwen_graded.jsonl', encoding='utf-8')]; emb = embed.remote(G)
    jobs = [('random', s) for s in range(20)] + [('toolset', s) for s in range(5)] + [('cross', s) for s in range(5)]
    json.dump(list(qwen_seed.starmap([(G, emb, k, s) for k, s in jobs])), open(H / 'qwen_results.json', 'w'))
