"""Traces for the qualitative-behaviour figures: every evaluated point and the
population at each iteration on 2-D shifted classical functions, plus
population size/spread on 30-D functions. Usage: python run_trace.py <out_dir>"""
import os, sys, pickle, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mh.core import Problem, Budget
from mh import classical as CL, proposed2 as PR

QUAL = [1, 3, 21, 28, 19, 30, 31, 32]
ALGS = ['BHIOA', 'GFOA', 'LO_BHIOA', 'LO_GFOA']


class TraceProblem(Problem):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.pts = []; self.pops = []
    def __call__(self, x):
        v = super().__call__(x); self.pts.append(np.clip(x, self.lb, self.ub)); return v
    def log_div(self, X):
        super().log_div(X)
        F = [float(self.f(x)) for x in X]
        self.pops.append((self.fe, np.array(X, float).copy(), np.array(F), self.best_f))


def trace(alg, f, lb, ub, fe, seed=7, n=30):
    P = TraceProblem(f, lb, ub, fe, n_ckpt=100)
    try:
        getattr(PR, alg)(P, n, np.random.default_rng(seed))
    except Budget:
        pass
    return dict(pts=np.array(P.pts), pops=P.pops, curve=np.array(P.curve))


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for alg in ALGS:
        fn = os.path.join(out, f'trace_{alg}.pkl')
        if os.path.exists(fn):
            continue
        T = {}
        for fid in QUAL:
            _, nm, g, lo, hi, _, _, fmin = CL.BY_ID[fid]
            f, o = CL.shifted(fid, 2)
            T[('2d', fid)] = trace(alg, f, lo * np.ones(2), hi * np.ones(2), 1500)
            T[('2d', fid)]['o'] = o
        for fid in (21, 30, 28, 32):
            _, nm, g, lo, hi, D, _, fmin = CL.BY_ID[fid]
            f, o = CL.shifted(fid)
            r = trace(alg, f, lo * np.ones(D), hi * np.ones(D), 15000)
            T[('30d', fid)] = dict(size=np.array([(p[0], len(p[1]), np.mean(np.std(p[1], 0))) for p in r['pops']]))
        pickle.dump(T, open(fn, 'wb'))
        print(alg, 'done', flush=True)
