"""Final designs used in papers P1-P4.

BHIOA  - Black-Headed Ibis Optimization Algorithm (bhioa2 in proposed.py), with
         ablation switches added here.
GFOA   - Grey Francolin Optimization Algorithm, version 2 (this file): a covey
         model built on covariance-matrix-adaptation evolution strategy
         (CMA-ES) mechanics with covey-flush restarts. Lineage (CMA-ES,
         Hansen & Ostermeier 2001; sep-CMA-ES, Ros & Hansen 2008; IPOP restarts,
         Auger & Hansen 2005) is stated in the manuscripts.
LO-*   - Levy-flight and opposition-based-learning enhanced variants. Both
         strategies act only when the search stalls (stagnation-triggered),
         plus opposition-based initialisation.
"""
import numpy as np
from .core import levy, init_pop, greedy, obl_init


# ====================================================================== BHIOA
def bhioa(P, n, rng, levy_on=False, obl_on=False, n_mult=6, p_front=0.11, H=6, levy_scale=0.5,
          k_probe=0.1, memory=True, probing=True, consolidate=True, stall=20):
    """BHIOA (see proposed.bhioa2 for the model description).

    Ablation switches: memory=False fixes F = 0.5, CR = 0.9 (no colony
    information centre); probing=False removes Phase 2; consolidate=False keeps
    the colony at n0 birds all season.
    LO strategies (levy_on / obl_on):
      * OBL initialisation (obl_on);
      * when the leader has not improved for `stall` iterations
        (default 20, chosen on the CEC 2022 development suite), the leader makes Levy flights (levy_on) and the
        worse half of the flock is replaced by opposite points inside the
        current flock bounds where better (obl_on).
    """
    D = P.dim
    n0 = int(min(max(n, n_mult * D), max(n, P.max_fe / 100))); nmin = 4   # at least ~100 sweeps of the budget
    X, F = obl_init(P, n0, rng) if obl_on else init_pop(P, n0, rng)
    MF = np.full(H, 0.5); MC = np.full(H, 0.5); k = 0
    A = np.empty((0, D))
    best_prev, still = F.min(), 0
    while True:
        N = len(X)
        order = np.argsort(F)
        npb = max(2, int(round(p_front * N)))
        SF, SC, dF = [], [], []
        for i in range(N):
            if memory:
                r = rng.integers(H)
                Fi = -1.0
                while Fi <= 0:
                    Fi = MF[r] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
                Fi = min(Fi, 1.0)
                CRi = float(np.clip(rng.normal(MC[r], 0.1), 0, 1))
            else:
                Fi, CRi = 0.5, 0.9
            pb = X[order[rng.integers(npb)]]
            r1 = rng.integers(N)
            while r1 == i:
                r1 = rng.integers(N)
            pool = np.vstack([X, A]) if len(A) else X
            r2 = rng.integers(len(pool))
            while r2 == i or r2 == r1:
                r2 = rng.integers(len(pool))
            v = X[i] + Fi * (pb - X[i]) + Fi * (X[r1] - pool[r2])
            v = np.where(v < P.lb, (P.lb + X[i]) / 2, v)
            v = np.where(v > P.ub, (P.ub + X[i]) / 2, v)
            m = rng.random(D) < CRi; m[rng.integers(D)] = True
            u = np.where(m, v, X[i])
            fu = P(u)
            if fu < F[i]:
                SF.append(Fi); SC.append(CRi); dF.append(F[i] - fu)
                A = np.vstack([A, X[i]]) if len(A) else X[i][None].copy()
                X[i], F[i] = u, fu
        if memory and SF:
            w = np.array(dF) / np.sum(dF); SF = np.array(SF); SC = np.array(SC)
            MF[k] = np.sum(w * SF ** 2) / max(np.sum(w * SF), 1e-30)
            MC[k] = np.sum(w * SC)
            k = (k + 1) % H
        if probing:
            order = np.argsort(F)
            rho = (1.0 - P.tau) ** 2 + 0.01
            for i in order[:max(1, int(k_probe * N))]:
                r1, r2 = rng.choice(N, 2, replace=False)
                m = rng.random(D) < 0.5; m[rng.integers(D)] = True
                probe = X[i] + rho * rng.normal(size=D) * np.abs(X[r1] - X[r2])
                greedy(P, X, F, i, np.where(m, probe, X[i]))
        # stagnation-triggered Levy / OBL
        if levy_on or obl_on:
            fb = F.min()
            still = 0 if fb < best_prev - 1e-12 * max(1.0, abs(best_prev)) else still + 1
            best_prev = min(best_prev, fb)
            if still >= stall:
                still = 0
                if levy_on:
                    b = int(np.argmin(F)); spread = X.max(0) - X.min(0) + 1e-12
                    for _ in range(3):
                        xn = X[b] + levy_scale * spread * levy(rng, D)
                        fn = P(np.clip(xn, P.lb, P.ub))
                        w = int(np.argmax(F))
                        if fn < F[w]:
                            X[w], F[w] = np.clip(xn, P.lb, P.ub), fn
                if obl_on:
                    wv = np.argsort(F)[len(F) // 2:]
                    a, bnd = X.min(0), X.max(0)
                    for i in wv:
                        xo = a + bnd - X[i] + 0.1 * rng.normal(size=D) * (bnd - a)
                        greedy(P, X, F, i, xo)
        if consolidate:
            Nn = int(round(n0 + (nmin - n0) * P.tau))
            if Nn < len(X):
                keep = np.argsort(F)[:Nn]; X, F = X[keep], F[keep]
        if len(A) > len(X):
            A = A[rng.choice(len(A), len(X), replace=False)]
        P.log_div(X)


# ====================================================================== GFOA
def gfoa(P, n, rng, levy_on=False, obl_on=False, lam_mult=3.0, sigma0=0.3, levy_p=0.5, levy_scale=0.1, restarts=True,
         covariance=True, paths=True, sep_above=100):
    """Grey Francolin Optimization Algorithm (version 2).

    Covey model. A covey of lam birds forages around the covey centre m.
    Each bird i steps from the centre along a direction drawn from the covey's
    learned "foraging shape" C (where food was found before) scaled by the
    covey stride sigma:  x_i = m + sigma * B D z_i,  z_i ~ N(0, I).
    Call-guided regrouping: the best mu = lam/2 birds call; louder (better)
    callers pull the covey centre more (log-rank weights). The covey keeps a
    memory of its recent drift (evolution paths) that lengthens the stride
    when moves are consistent and shortens it when they cancel, and reshapes C
    toward successful steps (rank-one and rank-mu updates).
    Burst flight and run to cover: when the covey stalls (no progress, stride
    collapsed, or shape degenerate) it is flushed; it re-forms elsewhere with a
    doubled covey size (increasing-population restart).
    Switches for ablation: covariance=False keeps C = I (isotropic covey);
    paths=False uses a fixed stride decay (no drift memory); restarts=False
    disables covey flushing.
    LO strategies: obl_on -> each covey's starting centre is the better of a
    random point and its opposite; levy_on -> on a flush, the new centre is a
    Levy flight from the best site found so far (probability 0.5), else random.
    """
    D = P.dim
    span = P.ub - P.lb
    sep = D > sep_above
    lam0 = int(round(lam_mult * (4 + int(3 * np.log(D)))))
    lam = max(lam0, 6)
    first = True
    while True:                                     # covey (re)formation
        # ---- starting centre
        if first or not levy_on or rng.random() >= levy_p:
            m = P.lb + rng.random(D) * span
        else:
            m = np.clip(P.best_x + levy_scale * span * levy(rng, D), P.lb, P.ub)
        if obl_on:
            mo = P.lb + P.ub - m
            fm, fo = P(m), P(mo)
            if fo < fm:
                m = mo
        first = False
        sigma = sigma0 * float(np.mean(span))
        mu = lam // 2
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
        mueff = 1.0 / np.sum(w ** 2)
        cc = (4 + mueff / D) / (D + 4 + 2 * mueff / D)
        cs = (mueff + 2) / (D + mueff + 5)
        c1 = 2 / ((D + 1.3) ** 2 + mueff)
        cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((D + 2) ** 2 + mueff))
        if sep:
            c1 *= (D + 2) / 3; cmu = min(1 - c1, cmu * (D + 2) / 3)
        if not covariance:
            c1 = cmu = 0.0
        damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (D + 1)) - 1) + cs
        chiN = np.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D ** 2))
        pc = np.zeros(D); ps = np.zeros(D)
        if sep:
            Cd = np.ones(D)
        else:
            B = np.eye(D); Dg = np.ones(D); C = np.eye(D); eig_gen = 0
        g = 0; hist = []; f_best_cov = np.inf
        while True:                                 # covey generations
            g += 1
            Z = rng.normal(size=(lam, D))
            if sep:
                Y = Z * np.sqrt(Cd)
            else:
                Y = (Z * Dg) @ B.T
            Xs = np.clip(m + sigma * Y, P.lb, P.ub)
            Fs = np.array([P(x) for x in Xs])
            Y = (Xs - m) / sigma                    # repaired steps
            idx = np.argsort(Fs)
            yw = w @ Y[idx[:mu]]
            m = m + sigma * yw
            if paths:
                if sep:
                    invsq = yw / np.sqrt(Cd)
                else:
                    invsq = B @ ((B.T @ yw) / Dg)
                ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * invsq
                hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * g)) / chiN < 1.4 + 2 / (D + 1)
                pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
            else:
                hsig = 1
            if covariance:
                Ym = Y[idx[:mu]]
                if sep:
                    Cd = ((1 - c1 - cmu) * Cd + c1 * (pc ** 2 + (1 - hsig) * cc * (2 - cc) * Cd)
                          + cmu * (w @ (Ym ** 2)))
                    Cd = np.maximum(Cd, 1e-300)
                else:
                    C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
                         + cmu * (Ym.T * w) @ Ym)
            if paths:
                sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
            else:
                sigma *= 0.985 if Fs[idx[0]] >= f_best_cov else 1.02
            sigma = min(sigma, 2 * float(np.mean(span)))
            if covariance and not sep and g - eig_gen > lam / (c1 + cmu + 1e-30) / D / 10:
                eig_gen = g
                C = np.triu(C) + np.triu(C, 1).T
                ev, B = np.linalg.eigh(C)
                ev = np.maximum(ev, 1e-300); Dg = np.sqrt(ev)
            f_best_cov = min(f_best_cov, Fs[idx[0]])
            hist.append(Fs[idx[0]])
            P.log_div(Xs)
            # ---- stall tests -> covey flush
            if restarts:
                scale = sigma * (np.sqrt(Cd.max()) if sep else Dg.max())
                flat = Fs[idx[0]] == Fs[idx[min(len(idx) - 1, int(0.7 * lam))]]
                L = 10 + int(30 * D / lam)
                stuck = len(hist) > L and min(hist[-L:]) >= min(hist[:-L]) - 1e-12 * max(1, abs(min(hist[:-L])))
                cond = (not sep) and Dg.max() / Dg.min() > 1e7
                if scale < 1e-12 * float(np.mean(span)) or flat or stuck or cond:
                    break
        lam = min(2 * lam, 1000)


# ---------------------------------------------------------------- wrappers
def BHIOA(P, n, rng): return bhioa(P, n, rng)
def BHIOA_L(P, n, rng): return bhioa(P, n, rng, levy_on=True)
def BHIOA_O(P, n, rng): return bhioa(P, n, rng, obl_on=True)
def LO_BHIOA(P, n, rng): return bhioa(P, n, rng, levy_on=True, obl_on=True)
def BHIOA_noMem(P, n, rng): return bhioa(P, n, rng, memory=False)
def BHIOA_noProbe(P, n, rng): return bhioa(P, n, rng, probing=False)
def BHIOA_noCons(P, n, rng): return bhioa(P, n, rng, consolidate=False)

def GFOA(P, n, rng): return gfoa(P, n, rng)
def GFOA_L(P, n, rng): return gfoa(P, n, rng, levy_on=True)
def GFOA_O(P, n, rng): return gfoa(P, n, rng, obl_on=True)
def LO_GFOA(P, n, rng): return gfoa(P, n, rng, levy_on=True, obl_on=True)
def GFOA_noCov(P, n, rng): return gfoa(P, n, rng, covariance=False)
def GFOA_noPath(P, n, rng): return gfoa(P, n, rng, paths=False)
def GFOA_noRestart(P, n, rng): return gfoa(P, n, rng, restarts=False)
