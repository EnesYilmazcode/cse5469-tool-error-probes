"""All report and deck figures, drawn from the saved result files. Run with system python."""
import json, textwrap, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Polygon, Arc, Ellipse
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#999', 'xtick.color': '#444', 'ytick.color': '#444', 'axes.linewidth': .8, 'svg.fonttype': 'none'})
BLUE, GRAY, LG, RED, INK, SUB, PALE, GREEN = '#1F4FD8', '#9A9A9A', '#D5D5D5', '#D9480F', '#111', '#666', '#DCE7FB', '#2B8A3E'
J = lambda f: json.load(open(f)); H, Q, M, CS, AS, AB, S2 = J('headline.json'), J('qwen_stats.json'), J('matched_direct.json'), J('conf_stack.json'), J('arg_stats_strict.json'), J('arg_stats.json'), J('steer2_stats.json')
def save(f, n): f.savefig(f'figs/{n}.png', dpi=300, facecolor='white'); plt.close(f)

# ---- 1. cartoon: the waiter
def person(ax, x, y, s=1, look='calm'):
    ax.add_patch(Polygon([[x - .62 * s, y - 1.5 * s], [x - .42 * s, y - .48 * s], [x + .42 * s, y - .48 * s], [x + .62 * s, y - 1.5 * s]], fc='#333', ec='none', zorder=2)); ax.add_patch(Polygon([[x - .13 * s, y - .48 * s], [x + .13 * s, y - .48 * s], [x, y - 1.0 * s]], fc='white', zorder=3))
    ax.add_patch(Polygon([[x - .17 * s, y - .62 * s], [x - .17 * s, y - .44 * s], [x + .17 * s, y - .62 * s], [x + .17 * s, y - .44 * s]], fc=BLUE, zorder=4)); ax.add_patch(Circle((x, y), .46 * s, fc='#F2C9A1', ec='#8A5A33', lw=1.1, zorder=5))
    ax.add_patch(matplotlib.patches.Wedge((x, y + .04 * s), .48 * s, 10, 170, width=.2 * s, fc='#4A3222', zorder=6))
    for d in (-.16, .16): ax.add_patch(Circle((x + d * s, y + .0 * s), .045 * s, fc=INK, zorder=7))
    if look == 'worry':
        for d, a in ((-.16, .05), (.16, -.05)): ax.plot([x + (d - .08) * s, x + (d + .08) * s], [y + (.12 - a) * s, y + (.12 + a) * s], color=INK, lw=1.4, zorder=8)
        ax.add_patch(Arc((x, y - .27 * s), .26 * s, .16 * s, theta1=20, theta2=160, color=INK, lw=1.4, zorder=8)); ax.add_patch(Ellipse((x + .52 * s, y + .22 * s), .1 * s, .17 * s, fc='#6FB7E9', ec='#3B86BD', lw=.7, zorder=8))
    else: ax.add_patch(Arc((x, y - .14 * s), .26 * s, .18 * s, theta1=200, theta2=340, color=INK, lw=1.4, zorder=8))
def pad(ax, x, y, lines, w=2.15, h=1.55):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.05', fc='#FFFDF3', ec='#888', lw=1)); ax.plot([x, x + w], [y + h - .16] * 2, color='#C99', lw=.8)
    for i, (t, c) in enumerate(lines): ax.text(x + .14, y + h - .42 - .33 * i, t, family='Segoe Print', fontsize=8, color=c, va='center')
f, ax = plt.subplots(figsize=(6.5, 2.55)); f.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 13); ax.set_ylim(0, 5.1); ax.axis('off')
for k, (cx, t) in enumerate(((0.25, 'Read the slip'), (4.55, 'Read the handwriting'), (8.85, 'Read the face'))):
    ax.text(cx, 4.8, t, fontsize=11, color=BLUE if k == 2 else INK, weight='bold', va='center')
pad(ax, .25, 2.2, [('table 4, pasta', INK), ('cheese', INK), ('+ tomato, basil', RED)])
pad(ax, 4.55, 2.2, [('table 4, pasta', INK), ('cheese', INK), ('', RED)]); xs = np.linspace(4.69, 6.3, 120); ax.plot(xs, 2.66 + .05 * np.sin(xs * 38) + .045 * np.sin(xs * 17), color=RED, lw=1.1)
person(ax, 9.75, 3.55, .92, 'worry'); pad(ax, 10.75, 2.2, [('table 4, pasta', INK), ('cheese', INK), ('+ __________', BLUE)])
for cx, a, b, c in ((.25, 'the text of the call', 'surface features, text embedding,\na second model as judge', SUB), (4.55, 'token confidence', 'how sure the model was\nof each word it wrote', SUB), (8.85, 'hidden state, read by a probe', 'available before the next\nword is on the paper', BLUE)):
    ax.text(cx, 1.55, a, fontsize=9.5, color=INK, va='center'); ax.text(cx, .78, b, fontsize=8.5, color=SUB, va='center', linespacing=1.35)
ax.plot([8.4, 8.4], [.35, 4.95], color=LG, lw=1); ax.text(0.25, .12, 'OUTSIDE THE MODEL', fontsize=7, color=GRAY, va='center'); ax.text(8.85, .12, 'INSIDE THE MODEL', fontsize=7, color=BLUE, va='center'); save(f, 'cartoon')

# ---- 2. detection on both models
f, A = plt.subplots(1, 2, figsize=(6.5, 2.5), gridspec_kw={'width_ratios': [1, 1.05]}); f.subplots_adjust(.09, .17, .985, .85, wspace=.32)
def e(v): return [[v[0] - v[1]], [v[2] - v[0]]]
for i, (nm, au) in enumerate((('Llama-3.1-8B', H['auroc']), ('Qwen3-8B', Q['auroc']))):
    for j, (k, c) in enumerate((('tokenprob', LG), ('outside_ens', GRAY), ('outside_plus_probe', BLUE))):
        x = i + (j - 1) * .27; v = au[k]; A[0].bar(x, v[0] - .5, .25, bottom=.5, color=c); A[0].errorbar(x, v[0], yerr=e(v), color='#333', lw=1); A[0].text(x, v[2] + .008, f'{v[0]:.2f}', ha='center', fontsize=8.5, weight='bold' if j == 2 else 'normal')
A[0].set_xticks([0, 1], ['Llama-3.1-8B', 'Qwen3-8B']); A[0].set_ylim(.5, 1); A[0].set_yticks([.5, .75, 1], ['0.5\ncoin flip', '0.75', '1.0']); A[0].set_title('AUROC, all calls', loc='left', fontsize=9.5); A[0].tick_params(length=0)
for i, o in enumerate((H['operating']['0.1'], Q['operating']['0.1'])):
    for j, (k, c) in enumerate((('tokenprob', LG), ('outside_ens', GRAY), ('outside_plus_probe', BLUE))):
        x = i + (j - 1) * .27; A[1].bar(x, 100 * o[k], .25, color=c); A[1].text(x, 100 * o[k] + 1.5, f'{100 * o[k]:.0f}%', ha='center', fontsize=8.5, weight='bold' if j == 2 else 'normal')
A[1].set_xticks([0, 1], ['Llama-3.1-8B', 'Qwen3-8B']); A[1].set_ylim(0, 100); A[1].set_yticks([0, 50, 100], ['0', '50%', '100%']); A[1].set_title('Wrong calls caught at 10% false alarms', loc='left', fontsize=9.5); A[1].tick_params(length=0)
f.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (LG, GRAY, BLUE)], ['token confidence', 'all outside signals', 'outside + probe'], ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(.53, 1.02), fontsize=8.5, handlelength=1, handleheight=1)
f.subplots_adjust(top=.77); save(f, 'detection')

# ---- 3. what is left as the match tightens
f, ax = plt.subplots(figsize=(6.5, 2.35)); f.subplots_adjust(.31, .2, .97, .88); rows = [('All calls', 'tools differ, shape differs', 'gain_over_conf', None), ('Same kind of prompt', 'same category, length, argument count', 'category', 'category'), ('Same tools', 'same tool list, length, argument count', 'toolset', 'toolset')]
for i, (a, b, k, t) in enumerate(rows):
    y = 2 - i; ax.text(-.37, y + .13, a, transform=ax.get_yaxis_transform(), fontsize=9.5, va='center', clip_on=False); ax.text(-.37, y - .17, b, transform=ax.get_yaxis_transform(), fontsize=7.5, color=SUB, va='center')
    for m, (v, c, mk) in enumerate(((CS['llama'][k] if t is None else M[t]['gain_over_conf'], BLUE, 'o'), (CS['qwen'][k] if t is None else Q[t]['gain_over_conf'], '#7C9BEA', 's'))):
        yy = y + .13 - .28 * m; ax.plot(v[1:], [yy, yy], color=c, lw=2); ax.plot(v[0], yy, mk, color=c, ms=6.5, mec='white'); ax.text(v[2] + .004, yy, f'{v[0]:+.3f}', fontsize=8.5, va='center')
ax.axvline(0, color='#444', lw=1); ax.set_ylim(-.5, 2.5); ax.set_xlim(-.06, .125); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xticks([-.05, 0, .05, .1], ['-0.05', '0', '+0.05', '+0.10']); ax.set_xlabel('AUROC added by the probe on top of token confidence (95% interval)', fontsize=8.5)
ax.plot([], [], 'o-', color=BLUE, label='Llama-3.1-8B'); ax.plot([], [], 's-', color='#7C9BEA', label='Qwen3-8B'); ax.legend(frameon=False, ncol=2, loc='upper right', bbox_to_anchor=(1.02, 1.2), fontsize=8.5, handlelength=1.4); save(f, 'matched')

# ---- 4. timing, both models
AQ = json.load(open('arg_stats_qwen.json')); f, AX = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True); f.subplots_adjust(.085, .24, .985, .8, wspace=.08)
for ax, a, nm in zip(AX, (AS['auroc'], AQ['auroc']), ('Llama-3.1-8B', 'Qwen3-8B')):
    for c, p, lab in ((GRAY, ('outside_before', 'outside'), 'outside signals'), (BLUE, ('probe_before_18', 'probe_end_18'), 'hidden state (probe)')):
        v = [a[p[0]], a[p[1]]]; other = a['probe_end_18' if c == GRAY else 'outside'][0]; dx = -.015 if c == GRAY else .015
        ax.plot([dx, 1 + dx], [v[0][0], v[1][0]], color=c, lw=2.2, marker='o', ms=7.5, mec='white', zorder=3, label=lab)
        for x, q in zip((dx, 1 + dx), v): ax.plot([x, x], q[1:], color=c, lw=1.3, alpha=.7)
        ax.text(-.07, v[0][0], f'{v[0][0]:.2f}', ha='right', va='center', fontsize=10.5, weight='bold', color=INK); ax.text(1.07, v[1][0] + (.007 if v[1][0] > other else -.007), f'{v[1][0]:.2f}', ha='left', va='center', fontsize=10.5, weight='bold', color=INK)
    ax.set_title(nm, loc='center', fontsize=9.5); ax.set_xlim(-.3, 1.3); ax.set_ylim(.64, .94); ax.set_yticks([.7, .8, .9], ['0.7', '0.8', '0.9']); ax.set_xticks([0, 1], ['', '']); ax.tick_params(length=0); tr = ax.get_xaxis_transform()
    for x, w, t in ((0, 'ingredients=', 'just before the value'), (1, "...=['pasta', ...]", 'just after the value')): ax.text(x, -.06, w, transform=tr, family='Consolas', fontsize=7.8, ha='center', va='top', color=INK); ax.text(x, -.17, t, transform=tr, fontsize=8.5, ha='center', va='top')
AX[0].set_ylabel('AUROC: will this value be wrong?', fontsize=8.5); h_, l_ = AX[0].get_legend_handles_labels(); f.legend(h_[::-1], l_[::-1], frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(.53, 1.01), fontsize=8.8, handlelength=1.6)
save(f, 'timing')

# ---- 5. real calls, coloured by the probe's warning before each value
R = J('arg_oof_strict.json'); s = np.mean(R['oof']['probe_before_18'], 0); pc = s.argsort().argsort() / (len(s) - 1); by = {}
for i, r in enumerate(R['rows']): by.setdefault(r['id'], []).append(i)
cm = matplotlib.colors.LinearSegmentedColormap.from_list('r', ['#F4F4F4', '#FCE3D6', '#F3A27A', '#D9480F'])
EX = [('multiple_184', 'Give me a recipe for a vegetarian pasta with cheese for 2 servings.', 'find_recipes', 'caught: the request never mentioned tomato or basil'), ('simple_python_267', 'Find the top rated modern sculpture exhibition happening in New York in the upcoming month.', '', 'caught: "upcoming" is not a month'), ('multiple_136', 'Provide me the official crime rate of violent crime in San Francisco in 2020.', '', "missed: the key wanted type='violent', and the warning went to state")]
f, ax = plt.subplots(figsize=(6.5, 3.3)); f.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 13); ax.set_ylim(.0, 6.6); ax.axis('off'); y = 6.35
for k, (i, req, _, note) in enumerate(EX):
    ax.text(.2, y, '“' + req + '”', fontsize=8.3, color=SUB, va='center', style='italic'); x = .2; y -= .62
    for q in by[i]:
        r = R['rows'][q]; t = r['arg'] + '=' + r['txt'].replace('"', "'"); w = len(t) * .118 + .22
        if x + w > 12.9: x = .2; y -= .72
        ax.add_patch(FancyBboxPatch((x, y - .25), w, .5, boxstyle='round,pad=0,rounding_size=.06', fc=cm(pc[q]), ec=RED if r['wrong'] else 'none', lw=1.6)); ax.text(x + w / 2, y, t, family='Consolas', fontsize=7.5, ha='center', va='center', color='white' if pc[q] > .9 else INK); ax.text(x + w / 2, y - .41, f'{100 * pc[q]:.0f}', fontsize=7, color=SUB, ha='center', va='center'); x += w + .15
    ax.text(.2, y - .72, note, fontsize=8.5, color=GREEN if k < 2 else RED, va='center'); y -= 1.38
ax.imshow(np.linspace(0, 1, 100)[None], extent=(8.6, 10.6, .12, .32), cmap=cm, aspect='auto'); ax.text(8.5, .22, 'low warning 0', fontsize=7.5, ha='right', va='center', color=SUB); ax.text(10.7, .22, '100 high warning', fontsize=7.5, va='center', color=SUB); ax.text(.2, .22, 'outlined = marked wrong by BFCL', fontsize=7.5, color=RED, va='center'); save(f, 'examples')

# ---- 6. steering
C = S2['conditions']; rows = [('No push', 'none', 0), ('Random direction (5)', 'random (5)', 0), ('Scrambled labels (5)', 'shuffled-label mean (5)', 0), ('Live minus static prompts', 'live_minus_static', 0), ('Several calls minus one call', 'multicall', 0), ('Probe direction, toward wrong', 'probe_plus', 1), ('Probe direction, toward right', 'probe_minus', 1), ('Wrong minus right', 'dom_plus', 2), ('   same, prompt type held fixed', 'domcat_plus', 2), ('   same, wrong-value errors only', 'value_only', 2), ('   same, one call and same ending', 'same_ending_single', 2), ('Right minus wrong', 'dom_minus', 2)]
f, A = plt.subplots(1, 2, figsize=(6.5, 3.5), sharey=True); f.subplots_adjust(.345, .13, .97, .91, wspace=.12); col = {0: GRAY, 1: BLUE, 2: RED}
for i, (n, k, g) in enumerate(rows):
    y = len(rows) - i; v = C[k]['vs_none']; o = C[k]['overcall_rate']; d = C[k]['overcall_vs_none']; base = C['none']['overcall_rate']
    A[0].plot([C['none']['acc'] + v[1], C['none']['acc'] + v[2]], [y, y], color=col[g], lw=2); A[0].plot(C[k]['acc'], y, 'o', color=col[g], ms=6.5, mec='white'); A[1].barh(y, o, .62, color=col[g]); A[1].text(o + .5, y, f'{o:.0f}%', va='center', fontsize=8.5); A[0].text(54.2, y, f"{C[k]['acc']:.0f}%", fontsize=8.5, va='center', ha='left')
A[0].axvline(C['none']['acc'], color='#444', lw=.8, ls=(0, (3, 3)), zorder=0); A[0].set_yticks([len(rows) - i for i in range(len(rows))], [r[0] for r in rows]); A[0].set_xlim(53.5, 80); A[0].set_xticks([60, 70, 80], ['60%', '70%', '80%']); A[1].set_xlim(0, 20); A[1].set_xticks([0, 10, 20], ['0', '10%', '20%'])
A[0].set_title('Calls right', loc='left', fontsize=9.5); A[1].set_title('Responses with too many calls', loc='left', fontsize=9.5)
for a_ in A: a_.tick_params(length=0); a_.spines['left'].set_visible(False)
save(f, 'steering')

# ---- 7. appendix: layers, transfer
lc = J('../results/e1_results.json')['layer_curve_seed0']; f, ax = plt.subplots(figsize=(6.5, 2.3)); f.subplots_adjust(.09, .19, .78, .96)
for p, c, n in (('resp', BLUE, 'last response token'), ('prompt', '#7C9BEA', 'last prompt token,\nbefore any answer')):
    v = [q['val_auroc'] for q in lc if q['pos'] == p]; ax.plot(v, color=c, lw=2); ax.text(32.6, v[-1], n, fontsize=8.5, va='center', color=INK)
ax.set_xlabel('layer', fontsize=8.5); ax.set_ylabel('validation AUROC', fontsize=8.5); ax.set_ylim(.5, 1); ax.set_xlim(0, 32.2); save(f, 'layers')
