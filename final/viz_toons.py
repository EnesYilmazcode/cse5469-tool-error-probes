"""Cartoon pieces for the slides: waiter, order slips, pasta bowls. Minimal text."""
src = open('figs.py', encoding='utf-8').read(); exec(src[:src.index("f, ax = plt.subplots(figsize=(6.5, 2.55))")]); RED = '#E02020'
def c(w, h, xl, yl): f = plt.figure(figsize=(w, h)); a = f.add_axes([0, 0, 1, 1]); a.axis('off'); a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect('equal'); return f, a
def slip(n, last):
    f, a = c(4.2, 3.2, (0, 2.1), (0, 1.6)); a.add_patch(FancyBboxPatch((.05, .05), 2, 1.5, boxstyle='round,pad=0,rounding_size=.05', fc='#FFFDF3', ec='#555', lw=2.5)); a.plot([.05, 2.05], [1.36] * 2, color='#C99', lw=2)
    for y, t in ((1.1, 'pasta'), (.72, 'cheese')): a.text(.22, y, t, family='Segoe Print', fontsize=25, va='center', color=INK)
    if last == 'text': a.text(.22, .33, 'tomato, basil', family='Segoe Print', fontsize=25, va='center', color=RED)
    if last == 'shaky': x = np.linspace(.22, 1.75, 300); a.plot(x, .33 + .06 * np.sin(x * 46) + .045 * np.sin(x * 19), color=RED, lw=3)
    if last == 'blank': a.plot([.22, .22], [.2, .46], color=BLUE, lw=4)
    save(f, n)
slip('v_slip', 'text'); slip('v_shaky', 'shaky'); slip('v_blank', 'blank')
import matplotlib.lines as ml
f, a = c(3.0, 4.2, (-1.5, 1.5), (-2.95, 1.25)); person(a, 0, 0, 1.9, 'worry'); [l.set_linewidth(4) for l in a.lines]; [p.set_linewidth(3) for p in a.patches if isinstance(p, Arc)]; save(f, 'v_waiter')
def bowl(n, extra):
    rng = np.random.RandomState(3); f, a = c(5, 3.6, (-2.5, 2.5), (-1.75, 1.85)); a.add_patch(Ellipse((0, .25), 4.3, 1.75, fc='#F4F4F4', ec='#555', lw=3, zorder=4)); t = np.linspace(np.pi, 2 * np.pi, 80); a.fill(np.r_[2.15 * np.cos(t), 2.15], np.r_[.25 + 1.75 * np.sin(t), .25], fc='#DCE7FB', ec='#555', lw=3, zorder=3); a.add_patch(Ellipse((0, .25), 3.8, 1.42, fc='#F7D98B', ec='none', zorder=5))
    for _ in range(46):
        r, th = np.sqrt(rng.rand()) * .78, rng.rand() * 6.28; x, y = 1.9 * r * np.cos(th), .3 + .66 * r * np.sin(th); s0 = rng.rand() * 360; a.add_patch(Arc((x, y), .9, .42, angle=rng.rand() * 60 - 30, theta1=s0, theta2=s0 + 200, color=rng.choice(['#E0AE4A', '#EBC064', '#C98F2E']), lw=4, zorder=6))
    for x, y, q in ((-.75, .5, 20), (.2, .72, -15), (.85, .25, 35), (-.2, .0, 5), (-1.2, .1, -30), (.45, .4, 60)): a.add_patch(matplotlib.patches.Rectangle((x, y), .34, .13, angle=q, fc='#FFF6D0', ec='#D9B84A', lw=1.3, zorder=8))
    if extra:
        for x, y in ((-.95, .42), (.62, .66), (.95, .0), (-.2, .28)): a.add_patch(Ellipse((x, y), .58, .4, fc='#E33B2E', ec='#A81F16', lw=2, zorder=9)); a.add_patch(Ellipse((x - .05, y + .04), .34, .2, fc='#F47A66', ec='none', zorder=10))
        for x, y, q in ((-.45, .72, 30), (.3, .12, -35), (1.28, .42, 60), (-1.4, .18, 10)): a.add_patch(Ellipse((x, y), .56, .24, angle=q, fc='#2CA02C', ec='#176B17', lw=2, zorder=11))
    save(f, n)
bowl('v_bowl0', False); bowl('v_bowl1', True)
