"""Figures for the preliminary report, from results/e1_results.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = json.load(open('results/e1_results.json'))
plt.rcParams.update({'font.family': 'serif', 'font.size': 10})

# Fig 1: AUROC by signal (mean +- sd over 5 seeds)
keys = [('auroc_surface', 'Surface +\nschema'), ('auroc_minilm', 'MiniLM\ntext'), ('auroc_tokenprob', 'Token\nprobability'),
        ('auroc_probe_prompt', 'Probe\n(prompt)'), ('auroc_probe_resp', 'Probe\n(response)'),
        ('auroc_outside_ens', 'Outside\nensemble'), ('auroc_outside_plus_probe', 'Outside +\nprobe'), ('auroc_shuffled_resp', 'Shuffled\nlabels')]
m = [np.mean([s[k] for s in R['per_seed']]) for k, _ in keys]
sd = [np.std([s[k] for s in R['per_seed']]) for k, _ in keys]
col = ['#9aa5b1'] * 3 + ['#5b8bd0', '#2f5fa8', '#9aa5b1', '#2f5fa8', '#d9d9d9']
fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.bar(range(len(keys)), m, yerr=sd, color=col, capsize=3)
for i, v in enumerate(m):
    ax.text(i, v + 0.025, f'{v:.3f}', ha='center', fontsize=8.5)
ax.axhline(0.5, color='k', lw=0.6, ls='--')
ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys], fontsize=8.5)
ax.set_ylim(0.4, 1.0); ax.set_ylabel('Test AUROC')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig1_auroc.png', dpi=200)

# Fig 2: validation AUROC by layer (seed 0)
fig, ax = plt.subplots(figsize=(7.2, 2.6))
for pos, lab, c in (('resp', 'Last response token', '#2f5fa8'), ('prompt', 'Last prompt token', '#d08a2f')):
    pts = sorted((d['layer'], d['val_auroc']) for d in R['layer_curve_seed0'] if d['pos'] == pos)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker='o', ms=3, label=lab, color=c)
tp = np.mean([s['auroc_tokenprob'] for s in R['per_seed']])
ax.axhline(tp, color='#777', ls=':', lw=1, label=f'Token probability (test, {tp:.3f})')
ax.set_xlabel('Layer (0 = embeddings)'); ax.set_ylabel('Validation AUROC')
ax.legend(fontsize=8, frameon=False); ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig2_layers.png', dpi=200)
print('ok')
