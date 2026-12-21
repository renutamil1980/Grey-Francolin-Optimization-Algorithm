"""Algorithm figures for P1-P10, drawn at printed width (6.2 in) with 14 pt text:
behaviour-to-operator maps, operator geometry, flowcharts, OBL and Levy
illustrations, qualitative behaviour (from traces) and population adaptation.
Usage: python algo_figs2.py <trace_dir> <out_dir>"""
import os, sys, pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mh import classical as CL
from mh.core import levy

FS = 14; W = 6.2
plt.rcParams.update({'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'legend.fontsize': FS, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'savefig.pad_inches': 0.03, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'axes.titlepad': 4, 'mathtext.fontset': 'stix', 'font.family': 'DejaVu Sans'})
MAIN = '#C00000'


def box(ax, x, y, w, h, txt, fc, ec='#333333'):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, txt, ha='center', va='center', fontsize=FS, linespacing=1.15)


def arrow(ax, p, q, color='k'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=14, lw=1.4, color=color, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------- behaviour maps
MAPS = {
    'BHIOA': [('Flock flies between\nfeeding patches, led by\nthe front birds', 'Flight toward a front\nmember plus the spacing\nof two flock mates'),
              ('Colony shares which\nflights found food', 'Memory of step strength F\nand crossover rate CR'),
              ('Tactile bill-tip probing\nof mud near good patches', 'Gaussian probe by the\nbest 10 %, reach shrinks\nover the season'),
              ('Abandoned feeding\npatches', 'Archive of replaced\npositions'),
              ('Colony thins out after\nthe breeding season', 'Linear colony size\nreduction from N0 to 4')],
    'GFOA': [('Covey forages around a\nshared centre', 'Birds sampled around\ncentre m with stride σ'),
             ('Better-fed birds call\nlouder and pull the covey', 'Centre moves to the\nweighted mean of the\nbest half (callers)'),
             ('Covey remembers where\nfood was and how it moved', 'Foraging shape C and\ndrift paths set the\nstride'),
             ('Disturbed covey makes a\nburst flight to cover', 'Restart elsewhere when\nprogress stalls'),
             ('Covey re-forms, often\nlarger', 'Restart with a doubled\ncovey size')],
}


def behaviour_map(alg, path):
    rows = MAPS[alg]; n = len(rows); rh = 1.25
    fig, ax = plt.subplots(figsize=(W, rh * n + 0.7)); ax.axis('off')
    ax.set_xlim(0, W); ax.set_ylim(0, rh * n + 0.6)
    ax.text(1.45, rh * n + 0.3, 'Bird behaviour', ha='center', weight='bold')
    ax.text(4.65, rh * n + 0.3, f'Operator in {alg}', ha='center', weight='bold')
    for k, (b, o) in enumerate(rows):
        y = rh * (n - k) - rh / 2
        box(ax, 1.45, y, 2.85, rh - 0.15, b, '#E8F5E9')
        box(ax, 4.65, y, 2.95, rh - 0.15, o, '#E3F2FD')
        arrow(ax, (2.9, y), (3.15, y))
    fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------ operator geometry
def bhioa_geometry(path):
    rng = np.random.default_rng(3)
    fig, axs = plt.subplots(1, 2, figsize=(W, 3.4))
    ax = axs[0]
    P = rng.normal(0, 1, (14, 2)) * [2.2, 1.6]
    ax.scatter(P[:, 0], P[:, 1], s=18, c='#9e9e9e')
    xi = np.array([-2.5, -1.5]); xf = np.array([1.8, 1.4]); r1 = np.array([2.6, -1.2]); r2 = np.array([0.6, -2.2])
    F = 0.6; v = xi + F * (xf - xi) + F * (r1 - r2)
    for p, lab, c in ((xi, r'$X_i$', 'k'), (xf, r'$X_f$', '#1565c0'), (r1, r'$X_{r1}$', '#6a1b9a'),
                      (r2, r'$X_{r2}$', '#6a1b9a'), (v, r'$V_i$', MAIN)):
        ax.scatter(*p, s=50, c=c, zorder=5); ax.text(p[0] + 0.15, p[1] + 0.2, lab, color=c)
    ax.annotate('', xi + F * (xf - xi), xi, arrowprops=dict(arrowstyle='-|>', lw=1.6, color='#1565c0'))
    ax.annotate('', v, xi + F * (xf - xi), arrowprops=dict(arrowstyle='-|>', lw=1.6, color='#6a1b9a'))
    ax.annotate('', r1, r2, arrowprops=dict(arrowstyle='-|>', lw=1.1, color='#6a1b9a', ls='--'))
    ax.set_title('(a) Flock flight'); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax = axs[1]
    for rho, al in ((1.0, 0.18), (0.55, 0.3), (0.2, 0.5)):
        ax.add_patch(Ellipse((0, 0), 2 * 2.6 * rho, 2 * 1.6 * rho, fc=MAIN, alpha=al, ec='none'))
    pr = rng.normal(size=(30, 2)) * [1.0, 0.6]
    ax.scatter(pr[:, 0], pr[:, 1], s=10, c='k')
    ax.scatter(0, 0, s=120, c=MAIN, marker='*', zorder=5)
    ax.text(0, -2.4, r'reach shrinks as $\tau \to 1$', ha='center')
    ax.set_xlim(-3.0, 3.0); ax.set_ylim(-2.8, 2.2)
    ax.set_title('(b) Tactile probing'); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def gfoa_geometry(path):
    rng = np.random.default_rng(5)
    fig, axs = plt.subplots(2, 2, figsize=(W, 6.0)); axs = axs.ravel()
    x, y = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-3, 5, 200))
    Z = (x - 1.5) ** 2 / 3 + (y - 2) ** 2 + 0.8 * (x - 1.5) * (y - 2)
    for ax in axs[:3]:
        ax.contour(x, y, Z, levels=12, colors='#bbbbbb', linewidths=0.7); ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
    axs[3].axis('off')
    m = np.array([-2.0, -1.0])
    Sm = rng.multivariate_normal(m, np.eye(2), 14)
    f = (Sm[:, 0] - 1.5) ** 2 / 3 + (Sm[:, 1] - 2) ** 2 + 0.8 * (Sm[:, 0] - 1.5) * (Sm[:, 1] - 2)
    best = np.argsort(f)[:7]
    ax = axs[0]
    ax.add_patch(Ellipse(m, 4, 4, fc='none', ec='#1565c0', lw=1.6))
    ax.scatter(Sm[:, 0], Sm[:, 1], s=18, c='#9e9e9e'); ax.scatter(Sm[best, 0], Sm[best, 1], s=30, c='#1565c0')
    ax.scatter(*m, s=60, c='k', marker='X'); ax.text(m[0] - 0.4, m[1] - 0.8, r'$m$')
    w = np.log(7.5) - np.log(np.arange(1, 8)); w /= w.sum(); mn = w @ Sm[best[np.argsort(f[best])]]
    ax.scatter(*mn, s=110, c=MAIN, marker='*'); ax.annotate('', mn, m, arrowprops=dict(arrowstyle='-|>', lw=1.6, color=MAIN))
    ax.set_title('(a) Calls move the centre')
    ax = axs[1]
    Cm = np.array([[1.6, -1.1], [-1.1, 1.3]]); ev, B = np.linalg.eigh(Cm)
    ang = np.degrees(np.arctan2(B[1, 1], B[0, 1]))
    ax.add_patch(Ellipse(mn, 4 * np.sqrt(ev[1]), 4 * np.sqrt(ev[0]), angle=ang, fc=MAIN, alpha=0.2, ec=MAIN, lw=1.6))
    S2 = rng.multivariate_normal(mn, Cm, 14)
    ax.scatter(S2[:, 0], S2[:, 1], s=18, c='#1565c0'); ax.scatter(*mn, s=110, c=MAIN, marker='*')
    ax.set_title(r'(b) Learned shape $C$')
    ax = axs[2]
    ax.scatter(1.5, 2, s=110, c=MAIN, marker='*')
    for c, s in (((-3, 3.8), 0.7), ((3.2, -2.2), 1.1)):
        ax.add_patch(Ellipse(c, 2 * s, 2 * s, fc='#1565c0', alpha=0.2, ec='#1565c0', lw=1.6))
        ax.annotate('', c, (1.5, 2), arrowprops=dict(arrowstyle='-|>', lw=1.6, ls='--', color='#1565c0'))
    ax.set_title('(c) Burst flight')
    axs[3].text(0.0, 0.5, 'When the stride collapses\nor progress stops, the\ncovey re-forms elsewhere\nwith ' + r'$\lambda \leftarrow 2\lambda$' + '.',
                va='center', transform=axs[3].transAxes)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- flowcharts
def flowchart(steps, path, decision_idx, labels=('Yes', 'No'), loop_to=2):
    sh = 0.86
    H = sh * len(steps)
    fig, ax = plt.subplots(figsize=(W, H + 0.2)); ax.axis('off')
    ax.set_xlim(0, W); ax.set_ylim(-0.1, H + 0.1)
    ys = [H - sh / 2 - sh * k for k in range(len(steps))]
    cx, bw, bh = 2.85, 5.3, sh - 0.22
    for k, (txt, kind) in enumerate(steps):
        y = ys[k]
        if kind == 'dec':
            d = np.array([[cx, y + bh / 2 + 0.04], [cx + 1.9, y], [cx, y - bh / 2 - 0.04], [cx - 1.9, y]])
            ax.add_patch(plt.Polygon(d, fc='#FFF3C4', ec='#333333', lw=1.2)); ax.text(cx, y, txt, ha='center', va='center')
        else:
            fc = {'term': '#E2EFDA', 'proc': '#DDEBF7', 'lo': '#E4DFEC', 'op': '#FCE4D6'}[kind]
            box(ax, cx, y, bw, bh, txt, fc)
        if k < len(steps) - 1:
            top = ys[k] - bh / 2 - (0.04 if kind == 'dec' else 0); bot = ys[k + 1] + bh / 2 + (0.04 if steps[k + 1][1] == 'dec' else 0)
            arrow(ax, (cx, top), (cx, bot))
            if kind == 'dec':
                ax.text(cx + 0.1, (top + bot) / 2, labels[1], va='center')
    dy = ys[decision_idx]; xr = cx + bw / 2 + 0.35
    ax.plot([cx + 1.9, xr, xr], [dy, dy, ys[loop_to]], color='k', lw=1.4)
    arrow(ax, (xr, ys[loop_to]), (cx + bw / 2, ys[loop_to])); ax.text(cx + 2.0, dy + 0.08, labels[0])
    fig.savefig(path); plt.close(fig)


FLOW = {
    'BHIOA': [('Start: set N, D, bounds and FEmax', 'term'),
              ('Initialise N0 ibises and evaluate them;\nmemory MF = MCR = 0.5; empty archive', 'proc'),
              ('Rank the colony; flock front = best 11 %', 'proc'),
              ('Flock flight: draw F and CR, move\ntoward the front, crossover, keep better', 'op'),
              ('Update memory from successful flights;\nreplaced birds enter the archive', 'proc'),
              ('Tactile probing by the best 10 %:\nGaussian probe with shrinking reach', 'op'),
              ('Consolidation: colony size falls\nlinearly to 4; weakest birds leave', 'proc'),
              ('FE < FEmax?', 'dec'),
              ('Return the leader and its fitness', 'term')],
    'GFOA': [('Start: set D, bounds and FEmax', 'term'),
             ('Form a covey of λ birds: random\ncentre m, stride σ, shape C = I', 'proc'),
             ('Sample the covey around m with\nstride σ and shape C; evaluate', 'op'),
             ('Callers (best half) move the\ncentre to their weighted mean', 'op'),
             ('Update the drift paths, stride σ\nand foraging shape C', 'proc'),
             ('Stall test: stride collapse, flat\nfitness or no progress', 'proc'),
             ('If stalled: burst flight, λ ← 2λ,\nre-form the covey', 'op'),
             ('FE < FEmax?', 'dec'),
             ('Return the best site found', 'term')],
}
FLOW_LO = {
    'BHIOA': FLOW['BHIOA'][:1] + [('OBL initialisation: best N0 of the\nrandom colony and its opposite', 'lo')] + FLOW['BHIOA'][2:7] +
             [('Leader stalled 20 iterations: Lévy\nflights and opposition jumps', 'lo')] + FLOW['BHIOA'][7:],
    'GFOA': FLOW['GFOA'][:1] + [('Form the covey; centre = better of a\nrandom point and its opposite', 'lo')] + FLOW['GFOA'][2:6] +
            [('If stalled: Lévy flight from the best\nsite (p = 0.5), OBL check, λ ← 2λ', 'lo')] + FLOW['GFOA'][7:],
}


# ------------------------------------------------------------ OBL and Levy
def obl_figure(path):
    fig, axs = plt.subplots(2, 1, figsize=(W, 6.4), gridspec_kw=dict(height_ratios=[1, 2.6]))
    ax = axs[0]
    a, b, x = 0.0, 10.0, 2.6
    ax.hlines(0, a, b, color='k', lw=1.6)
    for p, lab, c in ((a, r'$a$', 'k'), (b, r'$b$', 'k'), (x, r'$x$', '#1565c0'), (a + b - x, r'$\tilde{x} = a + b - x$', MAIN)):
        ax.plot(p, 0, 'o', ms=8, color=c); ax.text(p, 0.15, lab, ha='center', color=c)
    ax.set_ylim(-0.3, 0.5); ax.axis('off'); ax.set_title('(a) Opposite point in [a, b]')
    ax = axs[1]
    rng = np.random.default_rng(2)
    X = rng.normal([2.5, 3.0], [0.9, 0.7], (12, 2)); lo, hi = X.min(0), X.max(0)
    ax.add_patch(plt.Rectangle(lo, *(hi - lo), fc='#E3F2FD', ec='#1565c0', lw=1.2))
    Xo = lo + hi - X
    ax.scatter(X[:, 0], X[:, 1], s=30, c='#1565c0', label='Worse half')
    ax.scatter(Xo[:, 0], Xo[:, 1], s=30, c=MAIN, marker='s', label='Opposite points')
    for p, q in zip(X, Xo):
        ax.plot([p[0], q[0]], [p[1], q[1]], color='#bdbdbd', lw=0.7)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=2); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('(b) Opposition jump inside the flock bounds')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def levy_figure(path):
    rng = np.random.default_rng(11)
    fig, axs = plt.subplots(2, 1, figsize=(W, 7.4))
    ax = axs[0]
    L = levy(rng, 200000); G = rng.normal(0, 1, 200000)
    bins = np.linspace(-8, 8, 161)
    ax.hist(G, bins=bins, density=True, histtype='step', lw=1.8, color='#1565c0', label='Gaussian')
    ax.hist(L, bins=bins, density=True, histtype='step', lw=1.8, color=MAIN, label=r'Lévy ($\beta$ = 1.5)')
    ax.set_yscale('log'); ax.set_xlabel('Step length'); ax.set_ylabel('Density'); ax.legend(loc='upper right')
    ax.set_title('(a) Step length distribution')
    ax = axs[1]
    for steps, c, lab in ((np.clip(levy(rng, (300, 2)), -30, 30), MAIN, 'Lévy flight'), (rng.normal(0, 1, (300, 2)), '#1565c0', 'Brownian walk')):
        P = np.cumsum(steps, 0); ax.plot(P[:, 0], P[:, 1], color=c, lw=1.0, label=lab)
    ax.legend(loc='best'); ax.set_aspect('equal'); ax.set_title('(b) Walks of 300 steps'); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------- qualitative behaviour
def qualitative(T, fids, alg, path):
    """Two functions per figure; for each: landscape and search history (row 1),
    trajectory, average fitness and convergence (row 2)."""
    fig = plt.figure(figsize=(W, 4.6 * len(fids)))
    gs = fig.add_gridspec(2 * len(fids), 6, hspace=0.95, wspace=1.5, height_ratios=[1.25, 1] * len(fids))
    for r, fid in enumerate(fids):
        tr = T[('2d', fid)]
        _, nm, g, lo, hi, _, _, fmin = CL.BY_ID[fid]
        o = tr['o']
        xs = np.linspace(lo, hi, 120); Xg, Yg = np.meshgrid(xs, xs)
        Z = np.array([[g(np.array([a, b]) - o) for a in xs] for b in xs])
        ax = fig.add_subplot(gs[2 * r, 0:3], projection='3d')
        ax.plot_surface(Xg, Yg, Z, cmap='viridis', lw=0, antialiased=True, rstride=3, cstride=3)
        ax.set_title(f'F{fid} {nm}'); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax = fig.add_subplot(gs[2 * r, 3:6])
        ax.contour(Xg, Yg, Z, levels=20, cmap='viridis', linewidths=0.6)
        P = tr['pts']; ax.scatter(P[:, 0], P[:, 1], s=3, c='k', alpha=0.4)
        ax.scatter(*o, s=90, c=MAIN, marker='*', zorder=6)
        ax.set_title('Search history'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_xticks([]); ax.set_yticks([])
        pops = tr['pops']; it = np.arange(1, len(pops) + 1)
        ax = fig.add_subplot(gs[2 * r + 1, 0:2])
        ax.plot(it, [p[1][0, 0] for p in pops], color='#1565c0', lw=1.6); ax.set_title('Trajectory')
        ax.set_xlabel('Iteration'); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax = fig.add_subplot(gs[2 * r + 1, 2:4])
        avg = np.array([np.mean(p[2]) - fmin for p in pops])
        ax.plot(it, np.maximum(avg, 1e-300), color='#2e7d32', lw=1.6); ax.set_yscale('log'); ax.set_title('Mean fitness')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=3)); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel('Iteration'); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax = fig.add_subplot(gs[2 * r + 1, 4:6])
        bst = np.array([p[3] - fmin for p in pops])
        ax.plot(it, np.maximum(bst, 1e-300), color=MAIN, lw=1.8); ax.set_yscale('log'); ax.set_title('Best fitness')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=3)); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel('Iteration'); ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    fig.savefig(path, dpi=250); plt.close(fig)


def adaptation(T, alg, path):
    fig, axs = plt.subplots(2, 1, figsize=(W, 6.6))
    names = {21: 'F21 Sphere', 30: 'F30 Rastrigin', 28: 'F28 Rosenbrock', 32: 'F32 Ackley'}
    cols = ['#1565c0', MAIN, '#2e7d32', '#6a1b9a']; ls = ['-', '--', '-.', ':']
    for c, l, fid in zip(cols, ls, (21, 30, 28, 32)):
        s = T[('30d', fid)]['size']
        axs[0].plot(s[:, 0], s[:, 1], color=c, ls=l, lw=1.8, label=names[fid])
        axs[1].plot(s[:, 0], np.maximum(s[:, 2], 1e-300), color=c, ls=l, lw=1.8, label=names[fid])
    for ax in axs:
        ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0)); ax.xaxis.get_offset_text().set_fontsize(FS)
    axs[1].set_xlabel('Function evaluations'); axs[0].set_ylabel('Colony size' if 'BHIOA' in alg else r'Covey size $\lambda$')
    axs[1].set_ylabel('Spread'); axs[1].set_yscale('log')
    axs[0].set_title('(a) Population size'); axs[1].set_title('(b) Population spread')
    axs[0].legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


if __name__ == '__main__':
    trd, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    for alg in ('BHIOA', 'GFOA'):
        behaviour_map(alg, f'{out}/behaviour_map_{alg}.png')
        flowchart(FLOW[alg], f'{out}/flowchart_{alg}.png', decision_idx=len(FLOW[alg]) - 2, loop_to=2)
        flowchart(FLOW_LO[alg], f'{out}/flowchart_LO_{alg}.png', decision_idx=len(FLOW_LO[alg]) - 2, loop_to=2)
    bhioa_geometry(f'{out}/geometry_BHIOA.png'); gfoa_geometry(f'{out}/geometry_GFOA.png')
    obl_figure(f'{out}/obl_illustration.png'); levy_figure(f'{out}/levy_illustration.png')
    for alg in ('BHIOA', 'GFOA', 'LO_BHIOA', 'LO_GFOA'):
        fn = f'{trd}/trace_{alg}.pkl'
        if not os.path.exists(fn):
            continue
        T = pickle.load(open(fn, 'rb'))
        for k, fids in enumerate(([1, 3], [21, 28], [19, 30], [31, 32])):
            qualitative(T, fids, alg, f'{out}/qual{k}_{alg}.png')
        adaptation(T, alg, f'{out}/adaptation_{alg}.png')
    print('ok')
