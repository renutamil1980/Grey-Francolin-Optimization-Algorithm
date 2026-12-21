"""Parameter-sensitivity runs (CEC 2017, D = 10, 10,000 evaluations, 5 runs).
Usage: python run_sens.py <out_dir> P1|P2|P3|P4"""
import os, sys, itertools, time, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mh.core import run
from mh import proposed2 as PR

FIDS = [1, 4, 5, 7, 10, 11, 13, 16, 20, 22, 26, 29]
D, FE, RUNS = 10, 10000, 5
GRID = {
    'P1': ('bhioa', dict(), 'n_mult', [2, 4, 6, 8, 10], 'p_front', [0.05, 0.11, 0.2, 0.3]),
    'P2': ('gfoa', dict(), 'lam_mult', [1, 2, 3, 4, 6], 'sigma0', [0.1, 0.2, 0.3, 0.5]),
    'P3': ('bhioa', dict(levy_on=True, obl_on=True), 'stall', [5, 10, 20, 40, 80], 'levy_scale', [0.1, 0.25, 0.5, 1.0]),
    'P4': ('gfoa', dict(levy_on=True, obl_on=True), 'levy_p', [0.25, 0.5, 0.75, 1.0], 'levy_scale', [0.05, 0.1, 0.2, 0.4]),
}

if __name__ == '__main__':
    out, pid = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f'sens_{pid}.npz')
    if os.path.exists(fn):
        sys.exit(0)
    from opfunu.cec_based import cec2017
    algname, base, p1, v1, p2, v2 = GRID[pid]
    alg = getattr(PR, algname)
    R = np.zeros((len(v1), len(v2), len(FIDS), RUNS))
    t0 = time.time()
    for k, f in enumerate(FIDS):
        fo = getattr(cec2017, f'F{f}2017')(ndim=D)
        for i, a in enumerate(v1):
            for j, b in enumerate(v2):
                kw = dict(base); kw[p1] = a; kw[p2] = b
                for s in range(RUNS):
                    R[i, j, k, s] = run(alg, fo.evaluate, -100 * np.ones(D), 100 * np.ones(D), FE, seed=500 + s, **kw)[0] - fo.f_global
        print(pid, f, round(time.time() - t0), flush=True)
    np.savez(fn, R=R, fids=FIDS, p1=p1, v1=v1, p2=p2, v2=v2)
