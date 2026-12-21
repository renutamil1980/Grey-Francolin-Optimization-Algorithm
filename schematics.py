"""Schematic drawings of the eight engineering design problems (original
drawings made for this work; variables labelled as in mh/engineering.py)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, Polygon, Wedge, Arc

OUT = sys.argv[1] if len(sys.argv) > 1 else 'figures/engineering'
os.makedirs(OUT, exist_ok=True)
FS = 14
EDGE = '#1F3864'; FILL = '#D6E0F0'; ACC = '#C0504D'


def arrow(ax, p, q, txt=None, off=(0, 0), two=True, color='k'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='<|-|>' if two else '-|>', mutation_scale=12,
                                 color=color, lw=1.2))
    if txt:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], txt, ha='center', va='center',
                fontsize=FS, color=color)


def new(w=5.5, h=3.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_aspect('equal'); ax.axis('off')
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=300, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


# 1 pressure vessel
fig, ax = new()
ax.add_patch(Rectangle((2, 1), 6, 3, fc=FILL, ec=EDGE, lw=2))
ax.add_patch(Wedge((2, 2.5), 1.5, 90, 270, fc=FILL, ec=EDGE, lw=2))
ax.add_patch(Wedge((8, 2.5), 1.5, -90, 90, fc=FILL, ec=EDGE, lw=2))
ax.plot([2, 8], [2.5, 2.5], ls='--', c='grey', lw=1)
arrow(ax, (2, 0.5), (8, 0.5), 'L', (0, -0.35))
arrow(ax, (5, 2.5), (5, 4), 'R', (0.35, 0))
ax.annotate('$T_s$ (shell)', (6.5, 4), (6.8, 5.0), fontsize=FS, arrowprops=dict(arrowstyle='-', lw=1))
ax.annotate('$T_h$ (head)', (9.3, 3.2), (9.2, 4.6), fontsize=FS, arrowprops=dict(arrowstyle='-', lw=1))
ax.set_xlim(0, 11); ax.set_ylim(-0.3, 5.5)
save(fig, 'pressure_vessel')

# 2 welded beam
fig, ax = new()
ax.add_patch(Rectangle((0, 0), 1, 5, fc='#BBBBBB', ec='k', hatch='///'))
ax.add_patch(Rectangle((1.4, 2.0), 7, 1.0, fc=FILL, ec=EDGE, lw=2))
ax.add_patch(Polygon([[1, 3.0], [1.4, 3.0], [1.4, 3.35]], fc=ACC, ec=ACC))
ax.add_patch(Polygon([[1, 2.0], [1.4, 2.0], [1.4, 1.65]], fc=ACC, ec=ACC))
arrow(ax, (1.0, 3.7), (1.4, 3.7), None)
ax.text(1.2, 4.05, '$l$', ha='center', fontsize=FS)
ax.text(1.75, 3.5, '$h$ (weld)', fontsize=FS, color=ACC)
arrow(ax, (8.8, 2.0), (8.8, 3.0), '$t$', (0.35, 0))
arrow(ax, (1.4, 1.2), (8.4, 1.2), 'L = 14 in', (0, -0.4))
ax.add_patch(FancyArrowPatch((8.2, 4.4), (8.2, 3.05), arrowstyle='-|>', mutation_scale=16, color='k', lw=2))
ax.text(8.4, 4.4, 'P = 6000 lb', fontsize=FS)
ax.text(4.0, 2.35, 'bar width $b$', fontsize=FS)
ax.set_xlim(-0.2, 10.5); ax.set_ylim(0.3, 5.2)
save(fig, 'welded_beam')

# 3 three-bar truss
fig, ax = new(4.5, 3.6)
top = [(0, 4), (2, 4), (4, 4)]; node = (2, 1)
ax.plot([-0.5, 4.5], [4, 4], c='k', lw=3)
for x in np.linspace(-0.4, 4.4, 14):
    ax.plot([x, x + 0.25], [4, 4.3], c='k', lw=1)
for (p, lab) in zip(top, ['$A_1$', '$A_2$', '$A_1$']):
    ax.plot([p[0], node[0]], [p[1], node[1]], c=EDGE, lw=4)
    ax.text((p[0] + node[0]) / 2 + (0.35 if p[0] >= 2 else -0.45), (p[1] + node[1]) / 2, lab, fontsize=FS)
ax.add_patch(Circle(node, 0.12, fc='k'))
ax.add_patch(FancyArrowPatch(node, (2.9, 0.1), arrowstyle='-|>', mutation_scale=16, color=ACC, lw=2))
ax.text(3.0, 0.1, 'P', fontsize=FS, color=ACC)
ax.text(-0.9, 0.3, 'L = 100 cm', fontsize=FS - 1)
ax.set_xlim(-1, 5); ax.set_ylim(-0.3, 4.6)
save(fig, 'three_bar_truss')

# 4 gear train
fig, ax = new()
for (cx, cy, r, lab) in [(2, 2, 1.7, '$T_a$'), (2, 4.4, 0.7, '$T_b$'), (4.4, 4.4, 1.7, '$T_d$'), (4.4, 2.0, 0.7, '$T_f$')]:
    ax.add_patch(Circle((cx, cy), r, fc=FILL, ec=EDGE, lw=2))
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ax.scatter(cx + r * np.cos(th), cy + r * np.sin(th), s=6, c=EDGE)
    ax.text(cx, cy, lab, ha='center', va='center', fontsize=FS + 1)
ax.text(6.6, 3.2, 'gear ratio\n$T_b T_d/(T_a T_f)$\ntarget 1/6.931', fontsize=FS - 1, va='center')
ax.set_xlim(-0.2, 9.2); ax.set_ylim(-0.2, 6.3)
save(fig, 'gear_train')

# 5 cantilever beam
fig, ax = new(6, 2.6)
ax.add_patch(Rectangle((-0.5, -0.5), 0.5, 4, fc='#BBBBBB', ec='k', hatch='///'))
hs = [2.6, 2.2, 1.8, 1.4, 1.0]
for k, h in enumerate(hs):
    ax.add_patch(Rectangle((k * 2, 1.5 - h / 2), 2, h, fc=FILL, ec=EDGE, lw=2))
    ax.text(k * 2 + 1, 1.5, f'$x_{k+1}$', ha='center', va='center', fontsize=FS)
ax.add_patch(FancyArrowPatch((10, 3.4), (10, 2.05), arrowstyle='-|>', mutation_scale=16, color=ACC, lw=2))
ax.text(10.2, 3.2, 'P', fontsize=FS, color=ACC)
ax.set_xlim(-0.7, 11); ax.set_ylim(-0.2, 3.6)
save(fig, 'cantilever_beam')

# 6 spring
fig, ax = new(5, 2.6)
x = np.linspace(0, 8, 800); y = 1.0 * np.sin(2 * np.pi * x / 0.8)
ax.plot(x, y, c=EDGE, lw=3)
ax.plot([-0.6, 0], [0, 0], c='k', lw=2); ax.plot([8, 8.6], [0, 0], c='k', lw=2)
ax.add_patch(FancyArrowPatch((8.6, 0), (9.6, 0), arrowstyle='-|>', mutation_scale=16, color=ACC, lw=2))
ax.add_patch(FancyArrowPatch((-0.3, 0), (-0.3, 0), arrowstyle='-', color=ACC))
arrow(ax, (-1.2, -1.0), (-1.2, 1.0), '$D$', (-0.4, 0))
ax.text(4.6, 1.35, '$d$ = wire diameter', fontsize=FS)
ax.text(3.3, -1.75, '$N$ active coils', fontsize=FS)
ax.set_xlim(-1.8, 9.8); ax.set_ylim(-2.1, 1.9)
save(fig, 'tension_compression_spring')

# 7 speed reducer
fig, ax = new(5.5, 3.4)
ax.add_patch(Rectangle((0, 0), 8, 5, fc='none', ec='grey', lw=1.5, ls='--'))
ax.add_patch(Rectangle((0.4, 3.3), 7.2, 0.5, fc=FILL, ec=EDGE, lw=1.5))
ax.add_patch(Rectangle((0.4, 1.0), 7.2, 0.7, fc=FILL, ec=EDGE, lw=1.5))
ax.add_patch(Rectangle((2.5, 2.6), 0.6, 1.9, fc='#9FB6D9', ec=EDGE))
ax.add_patch(Rectangle((2.5, 0.2), 0.6, 2.4, fc='#9FB6D9', ec=EDGE))
ax.text(8.2, 3.55, 'shaft 1: $l_1=x_4$, $d_1=x_6$', fontsize=FS - 1, va='center')
ax.text(8.2, 1.35, 'shaft 2: $l_2=x_5$, $d_2=x_7$', fontsize=FS - 1, va='center')
ax.text(0, 5.4, 'pinion: $z=x_3$ teeth; face width $b=x_1$; module $m=x_2$', fontsize=FS - 1)
ax.set_xlim(-0.2, 14); ax.set_ylim(-0.2, 6.0)
save(fig, 'speed_reducer')

# 8 car side impact
fig, ax = new(5.5, 3.2)
ax.add_patch(Polygon([[0, 1], [1, 1], [1.5, 2.4], [5.5, 2.6], [6.6, 1.6], [8, 1.4], [8, 0.6], [0, 0.6]],
                     fc=FILL, ec=EDGE, lw=2))
for cx in (1.6, 6.4):
    ax.add_patch(Circle((cx, 0.55), 0.5, fc='#555555'))
parts = [(3.2, 1.9, 'B-pillar $x_1,x_2$'), (2.2, 1.2, 'floor side $x_3$'), (4.3, 1.2, 'cross members $x_4$'),
         (5.4, 2.0, 'door beam $x_5$'), (6.6, 2.3, 'belt-line $x_6$, roof rail $x_7$')]
for (px, py, t) in parts:
    ax.add_patch(Circle((px, py), 0.09, fc=ACC))
ax.text(0, 3.9, 'Thicknesses $x_1$–$x_7$; materials $x_8,x_9$;\nbarrier height $x_{10}$, hitting position $x_{11}$',
        fontsize=FS - 2)
ax.add_patch(FancyArrowPatch((4, -0.9), (4, 0.5), arrowstyle='-|>', mutation_scale=18, color=ACC, lw=2.5))
ax.text(4.15, -0.8, 'side barrier', fontsize=FS - 1, color=ACC)
for k, (px, py, t) in enumerate(parts):
    ax.text(8.4, 2.9 - 0.5 * k, f'● {t}', fontsize=FS - 2, color='k')
ax.set_xlim(-0.2, 13.5); ax.set_ylim(-1.1, 4.6)
save(fig, 'car_side_impact')
print('schematics written to', OUT)
