"""Re-implementations of the 14 comparison algorithms (2023-2026).

Each follows the core position-update equations of the original paper as
described there; where an original contains elaborate book-keeping
(population-size schedules, hyper-heuristic phase scoring) a simplified form
is used and marked "simplified". These are NOT the authors' reference codes.
All are minimisers that loop until the Problem budget is exhausted.
"""
import numpy as np
from .core import levy, init_pop, greedy


def _rand_other(rng, n, i):
    k = rng.integers(n - 1)
    return k if k < i else k + 1


# ------------------------------------------------------------------ CAO 2026
def CAO(P, n, rng):
    """Competition-Amensalism Optimization (Yilma & Woldegiorgis, 2026)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        b = int(np.argmin(F)); xb = X[b].copy()
        for j in range(n):
            k = _rand_other(rng, n, j)
            M = (X[j] + X[k]) / 2
            I1, I2 = rng.integers(1, 3, 2)
            r = rng.random(D)
            greedy(P, X, F, j, X[j] - r * (M * I1 - xb))
            greedy(P, X, F, k, X[k] - r * (M * I2 - xb))
            k = _rand_other(rng, n, j)
            greedy(P, X, F, j, X[j] - rng.uniform(0.5, 1, D) * (X[k] - xb))
            if F.min() < F[b]:
                b = int(np.argmin(F)); xb = X[b].copy()


# ------------------------------------------------------------------ OOA 2023
def OOA(P, n, rng):
    """Osprey Optimization Algorithm (Dehghani & Trojovsky, 2023)."""
    D = P.dim; t = 0
    X, F = init_pop(P, n, rng)
    while True:
        t += 1
        for i in range(n):
            better = np.where(F < F[i])[0]
            fish = X[rng.choice(better)] if len(better) else X[np.argmin(F)]
            I = rng.integers(1, 3, D)
            greedy(P, X, F, i, X[i] + rng.random(D) * (fish - I * X[i]))
            greedy(P, X, F, i, X[i] + (P.lb + rng.random(D) * (P.ub - P.lb)) / t)


# ----------------------------------------------------------------- RIME 2023
def RIME(P, n, rng, w=5.0):
    """RIME optimization (Su et al., 2023): soft-rime search + hard-rime puncture."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xb = X[b].copy()
        E = np.sqrt(max(tau, 1e-12))
        theta = np.pi * tau / 10
        beta = 1 - np.round(w * tau) / w
        # normalised fitness (worse individuals -> larger value -> more puncture)
        nf = (F - F.min()) / (np.ptp(F) + 1e-300)
        for i in range(n):
            xn = X[i].copy()
            soft = rng.random(D) < E
            r1 = 2 * rng.random(D) - 1; h = rng.random(D)
            xn[soft] = (xb + r1 * np.cos(theta) * beta * (h * (P.ub - P.lb) + P.lb))[soft]
            hard = rng.random(D) < nf[i]
            xn[hard] = xb[hard]
            greedy(P, X, F, i, xn)


# ------------------------------------------------------- Crayfish (COA) 2023
def COA(P, n, rng):
    """Crayfish Optimization Algorithm (Jia et al., 2023)."""
    D = P.dim; C3 = 3.0; mu, sig = 25.0, 3.0; C1 = 0.2
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        C2 = 2 - tau
        b = int(np.argmin(F)); xg = X[b].copy()
        temp = rng.random() * 15 + 20
        xl = X[rng.integers(n)]
        xshade = (xg + xl) / 2
        p = C1 * (1 / (np.sqrt(2 * np.pi) * sig)) * np.exp(-(temp - mu) ** 2 / (2 * sig ** 2))
        fshift = F - F.min() + 1e-12
        for i in range(n):
            if temp > 30:
                if rng.random() < 0.5:     # summer resort
                    xn = X[i] + C2 * rng.random(D) * (xshade - X[i])
                else:                      # competition
                    z = rng.integers(n)
                    xn = X[i] - X[z] + xshade
            else:                          # foraging
                Q = C3 * rng.random() * (fshift[i] / fshift[b])
                if Q > (C3 + 1) / 2:
                    xf = np.exp(-1 / Q) * xg
                    xn = X[i] + xf * p * (np.cos(2 * np.pi * rng.random(D)) - np.sin(2 * np.pi * rng.random(D)))
                else:
                    xn = (X[i] - xg) * p + p * rng.random(D) * X[i]
            greedy(P, X, F, i, xn)


# ------------------------------------------------------------ CoatiOA 2023
def CoatiOA(P, n, rng):
    """Coati Optimization Algorithm (Dehghani et al., 2023)."""
    D = P.dim; t = 0
    X, F = init_pop(P, n, rng)
    while True:
        t += 1
        b = int(np.argmin(F)); iguana = X[b].copy()
        for i in range(n // 2):
            I = rng.integers(1, 3, D)
            greedy(P, X, F, i, X[i] + rng.random(D) * (iguana - I * X[i]))
        G = P.lb + rng.random(D) * (P.ub - P.lb); fG = P(G)
        for i in range(n // 2, n):
            I = rng.integers(1, 3, D)
            if fG < F[i]:
                xn = X[i] + rng.random(D) * (G - I * X[i])
            else:
                xn = X[i] + rng.random(D) * (X[i] - G)
            greedy(P, X, F, i, xn)
        lbl, ubl = P.lb / t, P.ub / t
        for i in range(n):
            greedy(P, X, F, i, X[i] + (1 - 2 * rng.random(D)) * (lbl + rng.random(D) * (ubl - lbl)))


# ------------------------------------------------------------------ BKA 2024
def BKA(P, n, rng, p=0.9):
    """Black-winged Kite Algorithm (Wang et al., 2024)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        nn = 0.05 * np.exp(-2 * tau ** 2)
        b = int(np.argmin(F)); L = X[b].copy()
        for i in range(n):
            r = rng.random()
            if p < r:
                xn = X[i] + nn * (1 + np.sin(r)) * X[i]
            else:
                xn = X[i] + nn * (2 * r - 1) * X[i]
            greedy(P, X, F, i, xn)
            m = 2 * np.sin(rng.random() + np.pi / 2)
            ri = rng.integers(n)
            C = np.tan(np.pi * (rng.random(D) - 0.5))
            if F[i] < F[ri]:
                xn = X[i] + C * (X[i] - L)
            else:
                xn = X[i] + C * (L - m * X[i])
            greedy(P, X, F, i, xn)


# ------------------------------------------------------------------ CPO 2024
def CPO(P, n, rng, Tf=0.8, alpha=0.2):
    """Crested Porcupine Optimizer (Abdel-Basset et al., 2024); the cyclic
    population-reduction schedule is omitted (simplified)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xb = X[b].copy()
        gam = 2 * rng.random() * (1 - tau) ** tau
        for i in range(n):
            U1 = rng.random(D) > rng.random()
            if rng.random() < rng.random():          # exploration
                if rng.random() < rng.random():      # 1st defence: sight
                    y = (X[i] + X[rng.integers(n)]) / 2
                    xn = X[i] + rng.normal() * np.abs(2 * rng.random() * xb - y)
                else:                                # 2nd defence: sound
                    y = (X[i] + X[rng.integers(n)]) / 2
                    r1, r2 = rng.integers(n, size=2)
                    xn = (1 - U1) * X[i] + U1 * (y + rng.random() * (X[r1] - X[r2]))
            else:
                fs = F - F.min() + 1e-12
                St = np.exp(fs[i] / (fs.sum() + 1e-300))
                S = rng.random(D) * U1 * St
                delta = 1 if rng.random() < 0.5 else -1
                if rng.random() < Tf:                # 3rd defence: odour
                    r1, r2, r3 = rng.integers(n, size=3)
                    xn = (1 - U1) * X[i] + U1 * (X[r1] + St * (X[r2] - X[r3]) - rng.random() * delta * gam * S)
                else:                                # 4th defence: physical attack
                    Ft = rng.random(D) * (X[i] - xb)
                    xn = xb + (alpha * (1 - rng.random()) + rng.random()) * (delta * xb - X[i]) - rng.random() * delta * gam * Ft
            greedy(P, X, F, i, xn)


# ----------------------------------------------------------------- SBOA 2024
def SBOA(P, n, rng):
    """Secretary Bird Optimization Algorithm (Fu et al., 2024)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xb = X[b].copy()
        CF = (1 - tau) ** (2 * tau)
        for i in range(n):
            if tau < 1 / 3:
                r1, r2 = rng.integers(n, size=2)
                xn = X[i] + (X[r1] - X[r2]) * rng.random(D)
            elif tau < 2 / 3:
                RB = rng.normal(size=D)
                xn = xb + np.exp(tau ** 4) * (RB - 0.5) * (xb - X[i])
            else:
                RL = 0.5 * levy(rng, D)
                xn = xb + CF * X[i] * RL
            greedy(P, X, F, i, xn)
            if rng.random() < 0.5:
                RB = rng.normal(size=D)
                xn = xb + (2 * RB - 1) * (1 - tau) ** 2 * X[i]
            else:
                K = np.round(1 + rng.random())
                xn = X[i] + rng.random(D) * (X[rng.integers(n)] - K * X[i])
            greedy(P, X, F, i, xn)


# -------------------------------------------------------- Sea-horse SHO 2023
def SHO(P, n, rng, u=0.05, v=0.05, l=0.05):
    """Sea-Horse Optimizer (Zhao et al., 2023)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xe = X[b].copy()
        Y = X.copy()
        for i in range(n):                         # motor behaviour
            if rng.normal() > 0:
                th = rng.random(D) * 2 * np.pi
                rho = u * np.exp(th * v)
                xx, yy, zz = rho * np.cos(th), rho * np.sin(th), rho * th
                Y[i] = X[i] + levy(rng, D) * ((xe - X[i]) * xx * yy * zz + xe)
            else:
                bt = rng.normal(size=D)
                Y[i] = X[i] + rng.random(D) * l * bt * (X[i] - bt * xe)
        alpha = (1 - tau) ** (2 * tau)
        for i in range(n):                         # predation
            r2 = rng.random()
            if r2 > 0.1:
                Y[i] = alpha * (xe - rng.random(D) * Y[i]) + (1 - alpha) * xe
            else:
                Y[i] = (1 - alpha) * (Y[i] - rng.random(D) * xe) + alpha * Y[i]
        Y = P.clip(Y); FY = P.evaluate(Y)
        o = np.argsort(FY)
        fathers, mothers = Y[o[: n // 2]], Y[o[n // 2: 2 * (n // 2)]]
        r3 = rng.random((len(fathers), 1))
        off = P.clip(r3 * fathers + (1 - r3) * mothers); Fo = P.evaluate(off)
        A = np.vstack([X, Y, off]); B = np.concatenate([F, FY, Fo])
        idx = np.argsort(B)[:n]; X, F = A[idx].copy(), B[idx].copy()


# ----------------------------------------------------------------- WaOA 2023
def WaOA(P, n, rng):
    """Walrus Optimization Algorithm (Trojovsky & Dehghani, 2023)."""
    D = P.dim; t = 0
    X, F = init_pop(P, n, rng)
    while True:
        t += 1
        b = int(np.argmin(F)); sw = X[b].copy()
        for i in range(n):
            I = rng.integers(1, 3, D)
            greedy(P, X, F, i, X[i] + rng.random(D) * (sw - I * X[i]))
            k = _rand_other(rng, n, i)
            I = rng.integers(1, 3, D)
            if F[k] < F[i]:
                xn = X[i] + rng.random(D) * (X[k] - I * X[i])
            else:
                xn = X[i] + rng.random(D) * (X[i] - X[k])
            greedy(P, X, F, i, xn)
            lbl, ubl = P.lb / t, P.ub / t
            greedy(P, X, F, i, X[i] + (lbl + (ubl - rng.random(D) * lbl)))


# ---------------------------------------------------------------- Puma 2024
def PumaO(P, n, rng, PCR=0.5):
    """Puma Optimizer (Abdollahzadeh et al., 2024); hyper-heuristic phase
    scoring replaced by an exploration probability that decays with budget
    (simplified)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xb = X[b].copy()
        mbest = X.mean(0)
        for i in range(n):
            if rng.random() < 1 - tau:             # exploration
                if rng.random() < 0.5:
                    z = P.lb + rng.random(D) * (P.ub - P.lb)
                else:
                    a, bb, c, d, e, f = X[rng.choice(n, 6, replace=False)]
                    G = 2 * rng.random() - 1
                    z = a + G * (a - bb) + G * ((a - bb) - (c - d)) + G * ((c - d) - (e - f))
                j0 = rng.integers(D)
                mask = rng.random(D) <= PCR; mask[j0] = True
                xn = np.where(mask, z, X[i])
            else:                                  # exploitation: ambush / sprint
                if rng.random() >= 0.5:
                    L = rng.integers(0, 2)
                    xn = mbest * (1 - 2 * rng.random(D)) + (-1) ** L * rng.random(D) * xb / 2 \
                        if rng.random() > 0.5 else xb - 0.5 * (rng.random(D) * mbest - X[i])
                else:
                    r = X[rng.integers(n)]
                    xn = (mbest * xb - (2 * rng.random() - 1) * r) / (1 + 0.5 * rng.random())
                    xn = 0.5 * (xn + X[i]) + 0.1 * (xb - X[i]) * rng.normal(size=D)
            greedy(P, X, F, i, xn)


# --------------------------------------------------------------- Parrot 2024
def ParrotO(P, n, rng):
    """Parrot Optimizer (Lian et al., 2024)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        b = int(np.argmin(F)); xb = X[b].copy()
        xm = X.mean(0)
        for i in range(n):
            s = rng.integers(4)
            if s == 0:      # foraging
                xn = (X[i] - xb) * levy(rng, D) + rng.random() * (1 - tau) ** (2 * tau) * xm
            elif s == 1:    # staying
                xn = X[i] + xb * levy(rng, D) + rng.random() * np.ones(D)
            elif s == 2:    # communicating
                if rng.random() < 0.5:
                    xn = X[i] + 0.2 * rng.random() * (1 - tau) * (X[i] - xm)
                else:
                    xn = X[i] + 0.2 * rng.random() * np.exp(-tau / (rng.random() + 1e-12))
            else:           # fear of strangers
                xn = (X[i] + rng.random() * np.cos(0.5 * np.pi * tau) * (xb - X[i])
                      - np.cos(rng.random() * np.pi) * tau ** (2 / max(1, 1 / max(tau, 1e-3))) * (X[i] - xb))
            greedy(P, X, F, i, xn)


# ----------------------------------------------------------- Hippopotamus 2024
def HO(P, n, rng):
    """Hippopotamus Optimization Algorithm (Amiri et al., 2024)."""
    D = P.dim; t = 0
    X, F = init_pop(P, n, rng)
    while True:
        t += 1; tau = P.tau
        b = int(np.argmin(F)); dom = X[b].copy()
        for i in range(n // 2):                    # phase 1: position in river
            I1, I2 = rng.integers(1, 3, 2)
            grp = X[rng.choice(n, max(1, rng.integers(1, n)), replace=False)]
            MG = grp.mean(0)
            h = [I2 * rng.random(D) + 1, 2 * rng.random(D) - 1, rng.random(D),
                 I1 * rng.random(D) + 1, rng.random() * np.ones(D)]
            greedy(P, X, F, i, X[i] + h[rng.integers(5)] * (dom - I1 * X[i]))
            T = np.exp(-tau)
            if T > 0.6:
                xn = X[i] + h[rng.integers(5)] * (MG - dom)
            elif rng.random() > 0.5:
                xn = X[i] + h[rng.integers(5)] * (MG - dom)
            else:
                xn = P.lb + rng.random(D) * (P.ub - P.lb)
            greedy(P, X, F, i, xn)
        for i in range(n // 2, n):                 # phase 2: defence vs predator
            pred = P.lb + rng.random(D) * (P.ub - P.lb); fp = P(pred)
            RL = 0.05 * levy(rng, D)
            dist = np.abs(pred - X[i])
            bb = rng.uniform(2, 4); c = rng.uniform(1, 1.5); d = rng.uniform(2, 3); g = rng.uniform(-1, 1)
            if F[i] > fp:
                xn = RL * pred + (bb / (c - d * np.cos(2 * np.pi * g))) * (1 / (dist + 1e-12))
            else:
                xn = RL * pred + (bb / (c - d * np.cos(2 * np.pi * g))) * (1 / (2 * dist + rng.random(D)))
            greedy(P, X, F, i, xn)
        lbl, ubl = P.lb / t, P.ub / t                # phase 3: escape
        for i in range(n):
            s = [2 * rng.random(D) - 1, rng.random(), rng.normal()][rng.integers(3)]
            greedy(P, X, F, i, X[i] + rng.random(D) * (lbl + s * (ubl - lbl)))


# ----------------------------------------------------------------- NRBO 2024
def NRBO(P, n, rng, DF=0.6):
    """Newton-Raphson-Based Optimizer (Sowmya et al., 2024)."""
    D = P.dim
    X, F = init_pop(P, n, rng)
    while True:
        tau = P.tau
        delta = (1 - 2 * tau) ** 5
        b = int(np.argmin(F)); w = int(np.argmax(F))
        xb, xw = X[b].copy(), X[w].copy()
        for i in range(n):
            r1, r2 = rng.choice(n, 2, replace=False)
            a, bb = rng.random(), rng.random()
            rho = a * (xb - X[i]) + bb * (X[r1] - X[r2])
            dx = rng.random(D) * np.abs(xb - X[i])
            den = 2 * (xw + xb - 2 * X[i]); den[np.abs(den) < 1e-12] = 1e-12
            NRSR = rng.normal(size=D) * ((xw - xb) * dx) / den
            x1 = X[i] - NRSR + rho
            x2 = xb - NRSR + rho
            r = rng.random()
            x3 = X[i] - delta * (x2 - x1)
            xn = r * (r * x1 + (1 - r) * x2) + (1 - r) * x3
            if rng.random() < DF:                  # trap avoidance operator
                th1, th2 = 2 * rng.random() - 1, 2 * rng.random() - 1
                mu1 = 3 * rng.random() if rng.random() < 0.5 else 1
                mu2 = rng.random() if rng.random() < 0.5 else 1
                if rng.random() < 0.5:
                    xn = xn + th1 * (mu1 * xb - mu2 * X[i]) + th2 * delta * (mu1 * X.mean(0) - mu2 * X[i])
                else:
                    xn = xb + th1 * (mu1 * xb - mu2 * X[i]) + th2 * delta * (mu1 * X.mean(0) - mu2 * X[i])
            greedy(P, X, F, i, xn)


SET_BHIOA = ['CAO', 'OOA', 'RIME', 'COA', 'CoatiOA', 'BKA', 'CPO', 'SBOA']
SET_GFOA = ['CAO', 'OOA', 'SHO', 'WaOA', 'PumaO', 'ParrotO', 'HO', 'NRBO']
