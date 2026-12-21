import json, collections, numpy as np
by = collections.defaultdict(dict)
for f in ('steer_outputs_graded.jsonl', 'steer2_outputs_graded.jsonl', 'steer3_outputs_graded.jsonl', 'steer4_outputs_graded.jsonl'):
    for l in open(f, encoding='utf-8'): r = json.loads(l); by[r['condition']][r['id']] = r
ids = sorted(by['none']); rng = np.random.RandomState(0); bt = rng.randint(0, len(ids), (5000, len(ids)))
ci = lambda d: [100 * d.mean(), *np.percentile(100 * d[bt].mean(1), [2.5, 97.5])]
C = {k: np.array([by[k][i]['correct'] for i in ids], float) for k in by}; NC = {k: np.array([by[k][i]['n_calls'] for i in ids], float) for k in by}
P = {json.loads(l)['id']: json.loads(l) for l in open('../prompts.jsonl', encoding='utf-8')}; want = np.array([len(P[i]['ground_truth']) for i in ids])
over = {k: (NC[k] > want).astype(float) for k in by}; out = {'conditions': {}}
G = {'random (5)': [f'random_{s}' for s in range(5)], 'shuffled-label mean (5)': [f'shufmean_{s}' for s in range(5)]}; G.update({k: [k] for k in by if not k.startswith(('random', 'shufmean'))})
for k, m in {**G, **{q: [q] for q in by if q.startswith('shufmean')}}.items():
    c = np.mean([C[q] for q in m], 0); o = np.mean([over[q] for q in m], 0)
    out['conditions'][k] = {'acc': 100 * c.mean(), 'vs_none': ci(c - C['none']), 'overcall_rate': 100 * o.mean(), 'overcall_vs_none': ci(o - over['none']), 'changed': 100 * np.mean([[by[q][i]['response'] != by['none'][i]['response'] for i in ids] for q in m]), 'mean_calls': float(np.mean([NC[q] for q in m]))}
sh = np.mean([C[f'shufmean_{s}'] for s in range(5)], 0)
for k in ('dom_plus', 'domcat_plus', 'live_minus_static'): out[f'{k}_vs_shuffled_mean'] = ci(C[k] - sh)
broke = [i for i in ids if by['none'][i]['correct'] and not by['dom_plus'][i]['correct']]; out['dom_plus_broken'] = len(broke); out['dom_plus_broken_by_overcalling'] = sum(by['dom_plus'][i]['n_calls'] > len(P[i]['ground_truth']) for i in broke)
json.dump(out, open('steer2_stats.json', 'w'), indent=1)
for k, v in out['conditions'].items(): print(f"{k:26s} acc {v['acc']:.1f}  d {v['vs_none'][0]:+.1f} [{v['vs_none'][1]:+.1f},{v['vs_none'][2]:+.1f}]  over {v['overcall_rate']:.1f} d {v['overcall_vs_none'][0]:+.1f} [{v['overcall_vs_none'][1]:+.1f},{v['overcall_vs_none'][2]:+.1f}] changed {v['changed']:.0f}")
print({k: v for k, v in out.items() if k != 'conditions'})
