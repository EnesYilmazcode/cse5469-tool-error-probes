"""Figures for E2 (matched pairs) and E3 (transfer), from results/e2_summary.json, e3_summary.json, e1_extra_summary.json.

Same style as figures.py. Writes results/fig5_e2_matched.png, fig6_e3_transfer.png, fig7_gain_forest.png.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
BLUE, LIGHT, ORANGE, GREY, PALE = '#2f5fa8', '#8fb0e0', '#d08a2f', '#9aa5b1', '#d9d9d9'
E2 = json.load(open('results/e2_summary.json'))
E3 = json.load(open('results/e3_summary.json'))
X1 = json.load(open('results/e1_extra_summary.json'))

# Fig 5: AUROC per signal on all rows vs the two matched sets (same cross-fitted scores)
sig = [('surface', 'Surface'), ('minilm', 'MiniLM'), ('tokenprob', 'Token\nprob.'), ('probe_resp', 'Probe\n(resp.)'),
       ('outside_ens', 'Outside\nens.'), ('outside_plus_probe', 'Outside +\nprobe'), ('shuffled_resp', 'Shuffled\nlabels')]
tiers = [('all_rows', 'All rows', PALE), ('relaxed', f'Matched, same category ({E2["n_pairs"]["category"]} pairs)', LIGHT),
         ('strict', f'Matched, same tool set ({E2["n_pairs"]["toolset"]} pairs)', BLUE)]
fig, ax = plt.subplots(figsize=(7.4, 3.0)); w = 0.27
for t, (tier, lab, c) in enumerate(tiers):
    sm = E2['summary'][tier]
    m = [sm[f'auroc_{k}'][0] for k, _ in sig]; sd = [sm[f'auroc_{k}'][1] for k, _ in sig]
    ax.bar(np.arange(len(sig)) + (t - 1) * w, m, w * 0.92, yerr=sd, color=c, capsize=2, label=lab, error_kw={'lw': 0.8})
ax.axhline(0.5, color='k', lw=0.6, ls='--')
ax.set_xticks(range(len(sig))); ax.set_xticklabels([l for _, l in sig], fontsize=8.5)
ax.set_ylim(0.3, 1.0); ax.set_ylabel('AUROC (5 seeds)'); ax.legend(fontsize=7.5, frameon=False, loc='upper left', ncol=3)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig5_e2_matched.png', dpi=200)

# Fig 6: transfer splits, AUROC of the main signals
ETL = {'value': 'value', 'missing_or_extra_call': 'extra or\nmissing call', 'no_matching_call': 'no match', 'argument_count': 'arg.\ncount',
       'type': 'type', 'malformed': 'malformed', 'function_choice': 'function\nchoice'}
splits = [('toolset_grouped', 'Tool-set\ngrouped'), ('domain_disjoint', 'Unseen\nAPI families'), ('category_live', 'Test\nlive'),
          ('category_nonlive', 'Test\nnon-live')] + [(f'error_type_{k}', 'Unseen\n' + ETL[k]) for k in E3['error_types']]
splits = [s for s in splits if s[0] in E3['summary']]
sig = [('tokenprob', 'Token probability', GREY), ('outside_ens', 'Outside ensemble', PALE), ('probe_resp', 'Probe (response)', BLUE),
       ('outside_plus_probe', 'Outside + probe', ORANGE)]
fig, ax = plt.subplots(figsize=(7.4, 3.2)); w = 0.2
for t, (k, lab, c) in enumerate(sig):
    m = [E3['summary'][s][f'auroc_{k}'][0] for s, _ in splits]; sd = [E3['summary'][s][f'auroc_{k}'][1] for s, _ in splits]
    ax.bar(np.arange(len(splits)) + (t - 1.5) * w, m, w * 0.92, yerr=sd, color=c, capsize=1.5, label=lab, error_kw={'lw': 0.7})
ax.axhline(0.5, color='k', lw=0.6, ls='--')
ax.set_xticks(range(len(splits))); ax.set_xticklabels([l for _, l in splits], fontsize=7)
ax.set_ylim(0.3, 1.05); ax.set_ylabel('Test AUROC'); ax.legend(fontsize=7.5, frameon=False, loc='upper right', ncol=4)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig6_e3_transfer.png', dpi=200)

# Fig 7: stacked gain (outside + probe minus outside) with the mean seed CI, every condition on one axis
rows = [('E1, 20 seeds', X1['summary'], 'gain'), ('E1, live test rows', X1['summary'], 'live_gain'),
        ('E1, non-live test rows', X1['summary'], 'nonlive_gain'),
        ('E2 matched, same category', E2['summary']['relaxed'], 'gain'), ('E2 matched, same tool set', E2['summary']['strict'], 'gain')] + \
       [('E3 ' + lab.replace('\n', ' '), E3['summary'][s], 'gain') for s, lab in splits]
per = {'E1, 20 seeds': [r['gain_ci'] for r in X1['per_seed']], 'E1, live test rows': [r['live_gain_ci'] for r in X1['per_seed']],
       'E1, non-live test rows': [r['nonlive_gain_ci'] for r in X1['per_seed']],
       'E2 matched, same category': [r['gain_ci'] for r in E2['per_seed']['relaxed']],
       'E2 matched, same tool set': [r['gain_ci'] for r in E2['per_seed']['strict']]}
for s, lab in splits: per['E3 ' + lab.replace('\n', ' ')] = [r['gain_ci'] for r in E3['per_seed'][s]]
fig, ax = plt.subplots(figsize=(7.0, 0.28 * len(rows) + 0.9))
for i, (lab, sm, k) in enumerate(rows):
    m = sm[k][0]; lo = np.mean([c[0] for c in per[lab]]); hi = np.mean([c[1] for c in per[lab]])
    c = BLUE if lo > 0 else (ORANGE if hi < 0 else GREY)
    ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round'); ax.plot(m, i, 'o', color=c, ms=5)
ax.axvline(0, color='k', lw=0.6); ax.axvspan(-0.02, 0.02, color='#eeeeee', zorder=0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis()
ax.set_xlabel('AUROC gain from adding the probe to the outside ensemble\n(dot = mean over seeds, bar = mean per-seed 95% CI, grey band = +-0.02 margin)', fontsize=8)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig7_gain_forest.png', dpi=200)
print('ok')
