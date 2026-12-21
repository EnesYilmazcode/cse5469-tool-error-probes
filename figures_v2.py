"""Extra figures for the preliminary report (v2): pipeline diagram, per-split gain, transfer."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = json.load(open('results/e1_results.json'))
plt.rcParams.update({'font.family': 'serif', 'font.size': 10})
BLUE, ORANGE, GREY, DARK = '#2f5fa8', '#d08a2f', '#9aa5b1', '#333333'


def box(ax, x, y, w, h, text, fc='#ffffff', ec=DARK, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08', fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal')


def arrow(ax, x1, y1, x2, y2, color=DARK):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='->', color=color, lw=1.1))


# Fig 0: what the experiment does
fig, ax = plt.subplots(figsize=(7.4, 3.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.8); ax.axis('off')
box(ax, 0.0, 3.5, 2.0, 1.0, 'BFCL prompt\nrequest + tool list', fc='#f3f3f3')
box(ax, 2.6, 3.5, 2.2, 1.0, 'Llama-3.1-8B\nwrites a tool call', fc='#e8eef8', bold=True)
box(ax, 5.4, 3.5, 2.0, 1.0, 'Tool call, e.g.\nweather(city="Paris")', fs=8.5)
box(ax, 8.0, 3.5, 2.0, 1.0, 'BFCL checker\nright or wrong?', fc='#f3f3f3')
arrow(ax, 2.0, 4.0, 2.6, 4.0); arrow(ax, 4.8, 4.0, 5.4, 4.0); arrow(ax, 7.4, 4.0, 8.0, 4.0)
# inside reader
box(ax, 2.6, 1.7, 2.2, 1.0, 'PROBE\nreads the hidden state\n(inside the model)', fc='#dce6f5', ec=BLUE, fs=8.5)
arrow(ax, 3.7, 3.5, 3.7, 2.7, BLUE)
ax.text(3.8, 3.1, 'snapshot of numbers\nat one layer', fontsize=7.5, color=BLUE, va='center')
# outside readers
box(ax, 5.4, 1.7, 2.0, 1.0, 'OUTSIDE SIGNALS\nlength, text, token\nconfidence', fc='#f1ece2', ec=ORANGE, fs=8.5)
arrow(ax, 6.4, 3.5, 6.4, 2.7, ORANGE)
# scores to comparison
box(ax, 3.4, 0.1, 3.4, 0.95, 'Each one guesses "will this call fail?"\nScore them all with AUROC', fc='#ffffff', fs=8.5)
arrow(ax, 3.7, 1.7, 4.4, 1.05, BLUE); arrow(ax, 6.4, 1.7, 5.8, 1.05, ORANGE)
# label to scoring
arrow(ax, 9.0, 3.5, 6.8, 0.6, GREY)
ax.text(8.4, 1.9, 'true answer\n(the label)', fontsize=7.5, color='#666', ha='center')
fig.tight_layout(); fig.savefig('results/fig0_pipeline.png', dpi=200)

# Fig 3: per-split gain with 95% CI
seeds = R['per_seed']
fig, ax = plt.subplots(figsize=(6.4, 2.4))
for i, s in enumerate(seeds):
    lo, hi = s['gain_ci']
    ax.plot([lo, hi], [i, i], color=BLUE, lw=2)
    ax.plot(s['gain'], i, 'o', color=BLUE, ms=6)
    ax.text(hi + 0.003, i, f'{s["gain"]:+.3f}', va='center', fontsize=8.5)
ax.axvline(0, color='k', lw=0.8, ls='--')
ax.set_yticks(range(len(seeds))); ax.set_yticklabels([f'Split {s["seed"]}' for s in seeds])
ax.invert_yaxis()
ax.set_xlabel('AUROC gain from adding the probe (dot) with 95% interval (line)')
ax.set_xlim(-0.01, 0.09)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig3_gain.png', dpi=200)

# Fig 4: transfer vs in-distribution
tr = {t['held_out']: t for t in R['transfer_live_static']}
indist_probe = np.mean([s['auroc_probe_resp'] for s in seeds])
indist_tp = np.mean([s['auroc_tokenprob'] for s in seeds])
groups = ['Same mix\n(random split)', 'Train non-live,\ntest live', 'Train live,\ntest non-live']
probe = [indist_probe, tr['live']['auroc_probe_resp'], tr['static']['auroc_probe_resp']]
tp = [indist_tp, tr['live']['auroc_tokenprob'], tr['static']['auroc_tokenprob']]
x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(6.4, 2.6))
b1 = ax.bar(x - w / 2, probe, w, color=BLUE, label='Probe (inside)')
b2 = ax.bar(x + w / 2, tp, w, color=ORANGE, label='Token probability (outside)')
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f'{b.get_height():.2f}', ha='center', fontsize=8.5)
ax.axhline(0.5, color='k', lw=0.6, ls='--')
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=8.5)
ax.set_ylim(0.4, 1.0); ax.set_ylabel('Test AUROC')
ax.legend(fontsize=8, frameon=False, loc='upper right', ncol=2)
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig('results/fig4_transfer.png', dpi=200)
print('ok')
