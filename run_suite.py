"""Experiments for papers P1-P4.

Usage: python run_suite.py <out_dir> <n_workers> [stage,...]
Stages: cls (32 classical functions), eng (8 engineering problems), cec21, cec17,
        s100, s1000 (scalability on 12 classical functions).
One .npz per (stage, function, algorithm) holding all runs; finished jobs are
skipped, so the script can be resumed.
"""
import os, sys, time, warnings
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mh.core import run
from mh.registry2 import ALGS, PROPOSED, LOABL, OPABL, RIVALS
from mh import classical as CL, engineering as EN

POP = 30
FE_CLS = 15000          # 32 classical functions and scalability
RUNS = {'cls': 20, 'clsU': 5, 'eng': 20, 'cec21': 10, 'cec17': 10, 's100': 10, 's1000': 5}
ALL = PROPOSED + LOABL + RIVALS


def jobs(stages):
    J = []
    for st in stages:
        if st == 'cls':
            for fid in range(1, 33):
                for a in ALL + OPABL:
                    J.append(('cls', fid, a))
        elif st == 'clsU':
            for fid in range(1, 33):
                for a in PROPOSED + RIVALS:
                    J.append(('clsU', fid, a))
        elif st == 'eng':
            for p in EN.PROBLEMS:
                for a in PROPOSED + RIVALS:
                    J.append(('eng', p, a))
        elif st == 'cec21':
            for D in (10, 20):
                for fid in range(1, 11):
                    for a in ALL:
                        J.append((f'cec21D{D}', fid, a))
        elif st == 'cec17':
            for fid in range(1, 30):
                for a in PROPOSED + RIVALS:
                    J.append(('cec17D30', fid, a))
        elif st in ('s100', 's1000'):
            for fid in CL.SCAL:
                for a in PROPOSED + RIVALS:
                    J.append((st, fid, a))
    return J


def fname(out, j):
    st, fid, a = j
    return os.path.join(out, f"{st}_{str(fid).replace(' ', '_').replace('/', '-')}_{a}.npz")


def problem(st, fid):
    if st in ('cls', 'clsU'):                      # shifted (main) / unshifted (as published)
        _, _, f, lo, hi, D, _, fmin = CL.BY_ID[fid]
        if st == 'cls':
            f, _ = CL.shifted(fid)
        return f, lo * np.ones(D), hi * np.ones(D), FE_CLS, fmin
    if st in ('s100', 's1000'):
        _, _, f, lo, hi, _, _, fmin = CL.BY_ID[fid]
        D = 100 if st == 's100' else 1000
        f, _ = CL.shifted(fid, D)
        return f, lo * np.ones(D), hi * np.ones(D), FE_CLS, fmin
    if st == 'eng':
        f, lb, ub = EN.penalised(fid)
        return f, lb, ub, 15000, 0.0
    from opfunu.cec_based import cec2017, cec2021
    if st.startswith('cec21'):
        D = int(st[6:]); fo = getattr(cec2021, f'F{fid}2021')(ndim=D)
    else:
        D = 30; fo = getattr(cec2017, f'F{fid}2017')(ndim=D)
    return fo.evaluate, -100 * np.ones(D), 100 * np.ones(D), 1000 * D, fo.f_global


def do(args):
    out, j = args
    fn = fname(out, j)
    if os.path.exists(fn):
        return j, 0.0
    st, fid, a = j
    f, lb, ub, maxfe, fmin = problem(st, fid)
    runs = RUNS['cec17' if st.startswith('cec17') else 'cec21' if st.startswith('cec21') else st]
    t0 = time.time()
    best, curves, xs, times, div = [], [], [], [], None
    for s in range(runs):
        ts = time.time()
        b, x, c, d = run(ALGS[a], f, lb, ub, maxfe, seed=1000 + s, n=POP)
        times.append(time.time() - ts)
        best.append(b - fmin); curves.append(np.asarray(c) - fmin)
        xs.append(x if x.size <= 100 else x[:100])
        if s == 0 and d:
            d = np.array(d); idx = np.linspace(0, len(d) - 1, min(100, len(d))).astype(int); div = d[idx]
    np.savez_compressed(fn + '.tmp.npz', best=np.array(best), curves=np.array(curves), x=np.array(xs),
                        time=np.array(times), div=div if div is not None else np.zeros((0, 2)), maxfe=maxfe)
    os.replace(fn + '.tmp.npz', fn)
    return j, time.time() - t0


if __name__ == '__main__':
    out, nw = sys.argv[1], int(sys.argv[2])
    stages = sys.argv[3].split(',') if len(sys.argv) > 3 else ['cls', 'eng', 'cec21', 'cec17', 's100', 's1000', 'clsU']
    os.makedirs(out, exist_ok=True)
    J = [j for j in jobs(stages) if not os.path.exists(fname(out, j))]
    if os.environ.get('ALG_FILTER'):
        keep = set(os.environ['ALG_FILTER'].split(',')); J = [j for j in J if j[2] in keep]
    if os.environ.get('REVERSE'):
        J = J[::-1]
    print(len(J), 'jobs', flush=True); t0 = time.time()
    with Pool(nw) as pool:
        for k, (j, dt) in enumerate(pool.imap_unordered(do, [(out, j) for j in J], chunksize=1)):
            if k % 50 == 0:
                print(f'{k+1}/{len(J)} {j} {dt:.1f}s elapsed {time.time()-t0:.0f}s', flush=True)
    print('done', round(time.time() - t0), flush=True)
