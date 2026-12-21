"""Shared loading, features and the E1 classifier ladder, reused by analyze_e1_extra.py, analyze_e2.py, analyze_e3.py.

Features, groups, model choice (layer and C on validation only) and stacking on out-of-fold
train scores are copied from analyze_e1.py so the numbers stay comparable.
"""
import ast, glob, json, os, re
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUTSIDE = ['surface', 'tokenprob', 'minilm']
LAYERS = sorted(set(list(range(0, 33, 2)) + [32]))


class Data:
    pass


def nargs(resp):
    """Argument count over all calls, and whether the response parses as Python."""
    try:
        t = ast.parse(resp.strip(), mode='eval').body
        calls = t.elts if isinstance(t, (ast.List, ast.Tuple)) else [t]
        return sum(len(c.keywords) + len(c.args) for c in calls if isinstance(c, ast.Call)), True
    except Exception:
        return resp.count('='), False


def domain(name):
    """API family of a function name: 'Music_3_PlayMedia' -> 'Music', 'math.hypot' -> 'math'."""
    n = name.split('.')[0]
    m = re.match(r'^([A-Za-z]+)_\d+_', n)
    return m.group(1) if m else n


def load(root=HERE):
    d = Data()
    P = {json.loads(l)['id']: json.loads(l) for l in open(f'{root}/prompts.jsonl', encoding='utf-8')}
    L = [json.loads(l) for l in open(f'{root}/labels.jsonl', encoding='utf-8')]
    ids, HR, HP = [], [], []
    for f in sorted(glob.glob(f'{root}/out/c*.jsonl')):
        ids += [json.loads(l)['id'] for l in open(f)]
        HR.append(np.load(f.replace('.jsonl', '_resp.npy')))
        HP.append(np.load(f.replace('.jsonl', '_prompt.npy')))
    HR = np.concatenate(HR); HP = np.concatenate(HP)  # kept float16; one layer is cast at a time
    pos = {i: k for k, i in enumerate(ids)}
    L = [r for r in L if r['id'] in pos]
    idx = np.array([pos[r['id']] for r in L])
    d.HR, d.HP = HR[idx], HP[idx]
    del HR, HP
    d.P, d.L = P, L
    d.y = np.array([0 if r['correct'] else 1 for r in L])
    d.N = len(L)

    def surface(r):
        p = P[r['id']]; resp = r['response']; fn = p['function']
        names = [f['name'] for f in fn]
        called = re.findall(r'([A-Za-z_][\w\.]*)\s*\(', resp)
        req = sum(len(f['parameters'].get('required', [])) for f in fn)
        nprops = sum(len(f['parameters'].get('properties', {})) for f in fn)
        user = ' '.join(m['content'] for m in p['messages'] if m['role'] == 'user')
        return [len(user), len(resp), len(fn), req, nprops, len(called),
                resp.count('='), resp.strip().startswith('['), resp.strip().endswith(']'),
                sum(c in names for c in called) / max(len(called), 1),
                len(set(called)), resp.count('"') + resp.count("'"),
                any(ch.isdigit() for ch in user), p['category'].startswith('live'),
                'parallel' in p['category'], 'multiple' in p['category']]
    d.X_surf = np.array([surface(r) for r in L], dtype=np.float32)
    fk = ['n_tokens', 'lp_mean', 'lp_min', 'lp_sum', 'ent_mean', 'ent_max', 'margin_mean', 'margin_min', 'frac_lowconf']
    d.X_prob = np.array([[r['feats'][k] for k in fk] for r in L], dtype=np.float32)
    d.X_emb = np.load(f'{root}/results/minilm.npy')
    assert len(d.X_emb) == d.N
    groups = {}
    d.gid = np.array([groups.setdefault(' '.join(x['content'] for x in P[r['id']]['messages'] if x['role'] == 'user').strip().lower()[:200], len(groups)) for r in L])
    d.cat = np.array([P[r['id']]['category'] for r in L])
    d.live = np.array([c.startswith('live') for c in d.cat])
    d.etype = np.array([r['error_type'] or 'none' for r in L])
    d.toolset = [tuple(sorted(f['name'] for f in P[r['id']]['function'])) for r in L]
    d.doms = [frozenset(domain(f['name']) for f in P[r['id']]['function']) for r in L]
    d.ncalls = np.array([r['n_calls'] for r in L])
    na = [nargs(r['response']) for r in L]
    d.nargs = np.array([a for a, _ in na]); d.parses = np.array([b for _, b in na])
    d.ntok = np.array([r['feats']['n_tokens'] for r in L])
    d.fmt = [(r['response'].strip().startswith('['), r['response'].strip().endswith(']'), b) for r, (_, b) in zip(L, na)]
    d.feats = {'surface': d.X_surf, 'tokenprob': d.X_prob, 'minilm': d.X_emb}
    return d


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def layer(H, l, rows=None):
    return (H[:, l] if rows is None else H[rows, l]).astype(np.float32)


def fit_pick(X, y, tr, va, Cs=(0.001, 0.01, 0.1, 1.0)):
    best = None
    for C in Cs:
        m = lr(C).fit(X[tr], y[tr]); s = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or s > best[0]: best = (s, C)
    return best[1]


def oof(X, y, tr, C, seed):
    o = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        o[b] = lr(C).fit(X[tr[a]], y[tr[a]]).predict_proba(X[tr[b]])[:, 1]
    return o


def pick_layer(H, y, tr, va):
    best = None
    for l in LAYERS:
        m = lr(0.01).fit(layer(H, l, tr), y[tr]); s = roc_auc_score(y[va], m.predict_proba(layer(H, l, va))[:, 1])
        if best is None or s > best[0]: best = (s, l)
    return best[1]


def ladder(d, tr, va, te, seed, positions=('resp', 'prompt'), shuffled=True):
    """E1 protocol on one split. Returns test scores per signal and the chosen layers."""
    y = d.y
    trva = np.concatenate([tr, va])
    S, O, meta = {}, {}, {}
    for name, X in d.feats.items():
        C = fit_pick(X, y, tr, va)
        S[name] = lr(C).fit(X[trva], y[trva]).predict_proba(X[te])[:, 1]
        O[name] = oof(X, y, trva, C, seed)
    for tag in positions:
        H = d.HR if tag == 'resp' else d.HP
        l = pick_layer(H, y, tr, va)
        Xl = layer(H, l)
        C = fit_pick(Xl, y, tr, va)
        S[f'probe_{tag}'] = lr(C).fit(Xl[trva], y[trva]).predict_proba(Xl[te])[:, 1]
        if tag == 'resp':
            O['probe_resp'] = oof(Xl, y, trva, C, seed)
        meta[f'layer_{tag}'] = int(l); meta[f'C_{tag}'] = C
        if shuffled:
            ys = np.random.RandomState(100 + seed).permutation(y[trva])
            S[f'shuffled_{tag}'] = lr(C).fit(Xl[trva], ys).predict_proba(Xl[te])[:, 1]
        del Xl
    Ztr = np.column_stack([O[k] for k in OUTSIDE]); Zte = np.column_stack([S[k] for k in OUTSIDE])
    S['outside_ens'] = LogisticRegression(max_iter=1000).fit(Ztr, y[trva]).predict_proba(Zte)[:, 1]
    Ztr1 = np.column_stack([Ztr, O['probe_resp']]); Zte1 = np.column_stack([Zte, S['probe_resp']])
    S['outside_plus_probe'] = LogisticRegression(max_iter=1000).fit(Ztr1, y[trva]).predict_proba(Zte1)[:, 1]
    return S, meta


def fast_auc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_diff(yt, a, b, n=2000, seed=0, clusters=None):
    """Paired bootstrap 95% CI of AUROC(b) - AUROC(a). With clusters, resample whole clusters (e.g. matched pairs)."""
    rng = np.random.RandomState(seed); dd = []
    if clusters is not None:
        cu = np.unique(clusters); members = [np.where(clusters == c)[0] for c in cu]
    for _ in range(n):
        if clusters is None:
            i = rng.randint(0, len(yt), len(yt))
        else:
            i = np.concatenate([members[k] for k in rng.randint(0, len(cu), len(cu))])
        if yt[i].min() == yt[i].max(): continue
        dd.append(fast_auc(yt[i], b[i]) - fast_auc(yt[i], a[i]))
    return [float(x) for x in np.percentile(dd, [2.5, 97.5])]


SIGNALS = ['surface', 'tokenprob', 'minilm', 'probe_resp', 'probe_prompt', 'shuffled_resp', 'shuffled_prompt',
           'outside_ens', 'outside_plus_probe']


def evaluate(yt, S, seed, clusters=None, keys=None):
    """AUROC/AUPRC per signal, ensemble gain, probe minus each baseline, and probe selectivity, all with paired CIs."""
    row = {'n': int(len(yt)), 'n_wrong': int(yt.sum())}
    if yt.min() == yt.max():
        return row
    for k in (keys or SIGNALS):
        if k in S:
            row[f'auroc_{k}'] = float(roc_auc_score(yt, S[k]))
            row[f'auprc_{k}'] = float(average_precision_score(yt, S[k]))
    row['gain'] = row['auroc_outside_plus_probe'] - row['auroc_outside_ens']
    row['gain_ci'] = boot_diff(yt, S['outside_ens'], S['outside_plus_probe'], seed=seed, clusters=clusters)
    for k in OUTSIDE + ['outside_ens']:
        if f'auroc_{k}' not in row: continue
        row[f'probe_minus_{k}'] = row['auroc_probe_resp'] - row[f'auroc_{k}']
        row[f'probe_minus_{k}_ci'] = boot_diff(yt, S[k], S['probe_resp'], seed=seed, clusters=clusters)
    if 'auroc_shuffled_resp' in row:
        row['selectivity'] = row['auroc_probe_resp'] - row['auroc_shuffled_resp']
        row['selectivity_ci'] = boot_diff(yt, S['shuffled_resp'], S['probe_resp'], seed=seed, clusters=clusters)
    return row


def summarize(rows):
    """Mean and sd over seeds for scalar keys; count of seeds whose CI is above / below zero for CI keys."""
    out = {}
    keys = [k for k in rows[0] if not k.endswith('_ci') and isinstance(rows[0][k], (int, float)) and k != 'seed']
    for k in keys:
        v = [r[k] for r in rows if k in r]
        out[k] = [float(np.mean(v)), float(np.std(v))]
    for k in [k for k in rows[0] if k.endswith('_ci')]:
        cis = [r[k] for r in rows if k in r]
        out[k + '_above0'] = f'{sum(c[0] > 0 for c in cis)}/{len(cis)}'
        out[k + '_below0'] = f'{sum(c[1] < 0 for c in cis)}/{len(cis)}'
        out[k + '_inside_pm0.02'] = f'{sum(c[0] > -0.02 and c[1] < 0.02 for c in cis)}/{len(cis)}'
    return out


def group_split(gid, seed, fr=(0.6, 0.8)):
    rng = np.random.RandomState(seed)
    ug = rng.permutation(np.unique(gid))
    n = len(ug); a, b = int(fr[0] * n), int(fr[1] * n)
    return (np.where(np.isin(gid, ug[:a]))[0], np.where(np.isin(gid, ug[a:b]))[0], np.where(np.isin(gid, ug[b:]))[0])


def union_groups(*labelings):
    """Merge rows that share a label under any labeling (union-find), returning one group id per row."""
    n = len(labelings[0]); par = list(range(n))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for lab in labelings:
        first = {}
        for i, v in enumerate(lab):
            if v in first: par[f(i)] = f(first[v])
            else: first[v] = i
    roots = {}
    return np.array([roots.setdefault(f(i), len(roots)) for i in range(n)])


def jdump(obj, path):
    json.dump(obj, open(path, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
