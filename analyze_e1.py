"""E1 (+ cheap E2/E3 checks): outside-signal baselines vs. hidden-state probe for predicting tool-call failure.

Usage: python analyze_e1.py prompts.jsonl labels.jsonl out_dir results_dir
Splits: prompt-level 60/20/20, 5 seeds; layer and C chosen on validation only.
Ensembles are fit on out-of-fold train predictions, never on test scores.
"""
import glob, json, os, re, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

P = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1], encoding='utf-8')}
L = [json.loads(l) for l in open(sys.argv[2], encoding='utf-8')]
OUT, RES = sys.argv[3], sys.argv[4]
os.makedirs(RES, exist_ok=True)

# hidden states, aligned by id
ids, HR, HP = [], [], []
for f in sorted(glob.glob(f'{OUT}/c*.jsonl')):
    rows = [json.loads(l)['id'] for l in open(f)]
    ids += rows
    HR.append(np.load(f.replace('.jsonl', '_resp.npy')))
    HP.append(np.load(f.replace('.jsonl', '_prompt.npy')))
HR = np.concatenate(HR).astype(np.float32); HP = np.concatenate(HP).astype(np.float32)
pos = {i: k for k, i in enumerate(ids)}
L = [r for r in L if r['id'] in pos]
idx = np.array([pos[r['id']] for r in L])
HR, HP = HR[idx], HP[idx]
y = np.array([0 if r['correct'] else 1 for r in L])  # 1 = wrong (positive class)
N = len(y)
print('N', N, 'wrong', y.sum(), f'{y.mean():.3f}')

# ---------- outside signals ----------
def surface(r):
    p = P[r['id']]; resp = r['response']; fn = p['function']
    names = [f['name'] for f in fn]
    called = re.findall(r'([A-Za-z_][\w\.]*)\s*\(', resp)
    req = sum(len(f['parameters'].get('required', [])) for f in fn)
    nprops = sum(len(f['parameters'].get('properties', {})) for f in fn)
    user = ' '.join(m['content'] for m in p['messages'] if m['role'] == 'user')
    return [len(user), len(resp), len(fn), req, nprops, len(called),
            resp.count('='), resp.strip().startswith('['), resp.strip().endswith(']'),
            sum(c in names for c in called) / max(len(called), 1),  # schema validity: called names exist
            len(set(called)), resp.count('"') + resp.count("'"),
            any(ch.isdigit() for ch in user), p['category'].startswith('live'),
            'parallel' in p['category'], 'multiple' in p['category']]
X_surf = np.array([surface(r) for r in L], dtype=np.float32)
fk = ['n_tokens', 'lp_mean', 'lp_min', 'lp_sum', 'ent_mean', 'ent_max', 'margin_mean', 'margin_min', 'frac_lowconf']
X_prob = np.array([[r['feats'][k] for k in fk] for r in L], dtype=np.float32)

emb_path = f'{RES}/minilm.npy'
if os.path.exists(emb_path):
    X_emb = np.load(emb_path)
else:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    texts = []
    for r in L:
        p = P[r['id']]
        user = ' '.join(x['content'] for x in p['messages'] if x['role'] == 'user')
        schema = json.dumps([{k: f[k] for k in ('name', 'parameters')} for f in p['function']])[:1500]
        texts.append(f'REQUEST: {user}\nTOOLS: {schema}\nRESPONSE: {r["response"]}')
    X_emb = m.encode(texts, batch_size=64, show_progress_bar=True).astype(np.float32)
    np.save(emb_path, X_emb)

# groups: one prompt per row already; group near-duplicate live prompts by user text
groups = {}
gid = np.array([groups.setdefault(' '.join(x['content'] for x in P[r['id']]['messages'] if x['role'] == 'user').strip().lower()[:200], len(groups)) for r in L])

def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

def split(seed):
    rng = np.random.RandomState(seed)
    ug = rng.permutation(np.unique(gid))
    n = len(ug); a, b = int(.6 * n), int(.8 * n)
    tr, va, te = (np.isin(gid, ug[:a]), np.isin(gid, ug[a:b]), np.isin(gid, ug[b:]))
    return np.where(tr)[0], np.where(va)[0], np.where(te)[0]

def fit_pick(X, tr, va, Cs=(0.001, 0.01, 0.1, 1.0)):
    best = None
    for C in Cs:
        m = lr(C).fit(X[tr], y[tr]); s = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or s > best[0]: best = (s, C)
    return best[1]

def oof(X, tr, C, seed):
    o = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        o[b] = lr(C).fit(X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])[:, 1]
    return o

LAYERS = list(range(0, 33, 2)) + [32]
def pick_layer(H, tr, va):
    best = None
    for l in sorted(set(LAYERS)):
        m = lr(0.01).fit(H[tr, l], y[tr]); s = roc_auc_score(y[va], m.predict_proba(H[va, l])[:, 1])
        if best is None or s > best[0]: best = (s, l)
    return best[1], best[0]

def boot_diff(yt, a, b, n=2000, seed=0):
    rng = np.random.RandomState(seed); d = []
    for _ in range(n):
        i = rng.randint(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max(): continue
        d.append(roc_auc_score(yt[i], b[i]) - roc_auc_score(yt[i], a[i]))
    return np.percentile(d, [2.5, 97.5])

results, layer_curves = [], []
for seed in range(5):
    tr, va, te = split(seed)
    trva = np.concatenate([tr, va])
    row = {'seed': seed, 'n_test': len(te), 'test_wrong': int(y[te].sum())}
    feats = {'surface': X_surf, 'tokenprob': X_prob, 'minilm': X_emb}
    test_scores, oof_tr = {}, {}
    for name, X in feats.items():
        C = fit_pick(X, tr, va)
        m = lr(C).fit(X[trva], y[trva])
        test_scores[name] = m.predict_proba(X[te])[:, 1]
        oof_tr[name] = oof(X, trva, C, seed)
        row[f'auroc_{name}'] = roc_auc_score(y[te], test_scores[name])
    for tag, H in (('resp', HR), ('prompt', HP)):
        l, vs = pick_layer(H, tr, va)
        C = fit_pick(H[:, l], tr, va)
        m = lr(C).fit(H[trva, l], y[trva])
        test_scores[f'probe_{tag}'] = m.predict_proba(H[te, l])[:, 1]
        oof_tr[f'probe_{tag}'] = oof(H[:, l], trva, C, seed)
        row[f'auroc_probe_{tag}'] = roc_auc_score(y[te], test_scores[f'probe_{tag}'])
        row[f'auprc_probe_{tag}'] = average_precision_score(y[te], test_scores[f'probe_{tag}'])
        row[f'layer_{tag}'] = l
        if seed == 0:
            for ll in range(33):
                mm = lr(0.01).fit(H[tr, ll], y[tr])
                layer_curves.append({'pos': tag, 'layer': ll, 'val_auroc': roc_auc_score(y[va], mm.predict_proba(H[va, ll])[:, 1])})
        # shuffled-label control (Hewitt & Liang style)
        ys = np.random.RandomState(100 + seed).permutation(y[trva])
        ms = lr(C).fit(H[trva, l], ys)
        row[f'auroc_shuffled_{tag}'] = roc_auc_score(y[te], ms.predict_proba(H[te, l])[:, 1])
    # ensembles: outside-only vs outside + response probe (stacked on OOF scores)
    outside = ['surface', 'tokenprob', 'minilm']
    Ztr = np.column_stack([oof_tr[k] for k in outside]); Zte = np.column_stack([test_scores[k] for k in outside])
    e0 = LogisticRegression(max_iter=1000).fit(Ztr, y[trva]); s0 = e0.predict_proba(Zte)[:, 1]
    Ztr1 = np.column_stack([Ztr, oof_tr['probe_resp']]); Zte1 = np.column_stack([Zte, test_scores['probe_resp']])
    e1 = LogisticRegression(max_iter=1000).fit(Ztr1, y[trva]); s1 = e1.predict_proba(Zte1)[:, 1]
    row['auroc_outside_ens'] = roc_auc_score(y[te], s0); row['auroc_outside_plus_probe'] = roc_auc_score(y[te], s1)
    row['auprc_outside_ens'] = average_precision_score(y[te], s0); row['auprc_outside_plus_probe'] = average_precision_score(y[te], s1)
    row['gain'] = row['auroc_outside_plus_probe'] - row['auroc_outside_ens']
    row['gain_ci'] = list(boot_diff(y[te], s0, s1, seed=seed))
    # prompt-time comparison: prompt probe vs prompt+schema-only surface features
    pre = X_surf[:, [0, 2, 3, 4, 12, 13, 14, 15]]
    C = fit_pick(pre, tr, va); m = lr(C).fit(pre[trva], y[trva])
    row['auroc_prompt_only_surface'] = roc_auc_score(y[te], m.predict_proba(pre[te])[:, 1])
    results.append(row)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}))

# E3-lite: hold out each BFCL category family (non-live vs live) as an "unseen API family" proxy
transfer = []
fam = np.array(['live' if P[r['id']]['category'].startswith('live') else 'static' for r in L])
for hold in ('live', 'static'):
    tr = np.where(fam != hold)[0]; te = np.where(fam == hold)[0]
    if len(te) == 0 or len(tr) == 0 or y[te].min() == y[te].max() or y[tr].min() == y[tr].max():
        continue
    rng = np.random.RandomState(0); va = rng.choice(tr, len(tr) // 4, replace=False); tr2 = np.setdiff1d(tr, va)
    l, _ = pick_layer(HR, tr2, va)
    m = lr(0.01).fit(HR[tr, l], y[tr]); sp = m.predict_proba(HR[te, l])[:, 1]
    ms = lr(fit_pick(X_emb, tr2, va)).fit(X_emb[tr], y[tr]); se = ms.predict_proba(X_emb[te])[:, 1]
    mp = lr(fit_pick(X_prob, tr2, va)).fit(X_prob[tr], y[tr]); spb = mp.predict_proba(X_prob[te])[:, 1]
    transfer.append({'held_out': hold, 'n_test': len(te), 'test_wrong': int(y[te].sum()), 'layer': l,
                     'auroc_probe_resp': roc_auc_score(y[te], sp), 'auroc_minilm': roc_auc_score(y[te], se),
                     'auroc_tokenprob': roc_auc_score(y[te], spb)})
    print('transfer', transfer[-1])

json.dump({'per_seed': results, 'layer_curve_seed0': layer_curves, 'transfer_live_static': transfer,
           'N': int(N), 'n_wrong': int(y.sum())}, open(f'{RES}/e1_results.json', 'w'), indent=1, default=float)
keys = [k for k in results[0] if k.startswith('auroc') or k.startswith('auprc') or k == 'gain']
summary = {k: (float(np.mean([r[k] for r in results])), float(np.std([r[k] for r in results]))) for k in keys}
json.dump(summary, open(f'{RES}/e1_summary.json', 'w'), indent=1)
for k, (m, s) in summary.items():
    print(f'{k:32s} {m:.3f} +- {s:.3f}')
