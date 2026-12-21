"""Common framework: budgeted objective wrapper, helpers (Levy, OBL, bounds)."""
import numpy as np
from math import gamma, sin, pi


class Budget(Exception):
    """Raised when the function-evaluation budget is exhausted."""


class Problem:
    """Wraps a minimisation objective. Counts evaluations, tracks the best
    solution and records a convergence curve at `n_ckpt` evenly spaced
    checkpoints of the evaluation budget."""

    def __init__(self, f, lb, ub, max_fe, n_ckpt=50):
        self.f = f
        self.lb = np.asarray(lb, float)
        self.ub = np.asarray(ub, float)
        self.dim = self.lb.size
        self.max_fe = int(max_fe)
        self.fe = 0
        self.best_f = np.inf
        self.best_x = None
        self.ckpt = np.linspace(max_fe / n_ckpt, max_fe, n_ckpt).astype(int)
        self.curve = []
        self._k = 0
        self.div = []          # population diversity log (optional)

    def __call__(self, x):
        if self.fe >= self.max_fe:
            raise Budget
        x = np.clip(x, self.lb, self.ub)
        v = float(self.f(x))
        if not np.isfinite(v):
            v = 1e300
        self.fe += 1
        if v < self.best_f:
            self.best_f, self.best_x = v, x.copy()
        while self._k < len(self.ckpt) and self.fe >= self.ckpt[self._k]:
            self.curve.append(self.best_f)
            self._k += 1
        return v

    def evaluate(self, X):
        return np.array([self(x) for x in X])

    @property
    def tau(self):
        """Fraction of budget used (0..1)."""
        return self.fe / self.max_fe

    def clip(self, X):
        return np.clip(X, self.lb, self.ub)

    def init(self, n, rng):
        return self.lb + rng.random((n, self.dim)) * (self.ub - self.lb)

    def log_div(self, X):
        med = np.median(X, axis=0)
        self.div.append((self.fe, float(np.mean(np.abs(X - med)))))


def run(alg, f, lb, ub, max_fe, seed=0, n=30, **kw):
    """Run algorithm `alg` until the budget is used. Returns
    (best_f, best_x, curve, diversity_log)."""
    P = Problem(f, lb, ub, max_fe)
    rng = np.random.default_rng(seed)
    try:
        alg(P, n, rng, **kw)
        # algorithms loop forever; if one returns early, spend nothing more
    except Budget:
        pass
    while len(P.curve) < len(P.ckpt):
        P.curve.append(P.best_f)
    return P.best_f, P.best_x, np.array(P.curve), P.div


# ---------------------------------------------------------------- helpers
def levy(rng, size, beta=1.5):
    """Mantegna's algorithm for Levy-stable steps."""
    sig = (gamma(1 + beta) * sin(pi * beta / 2) /
           (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sig, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def obl_init(P, n, rng):
    """Opposition-based initialisation: keep the best n of X and its opposite."""
    X = P.init(n, rng)
    F = P.evaluate(X)
    Xo = P.lb + P.ub - X
    Fo = P.evaluate(Xo)
    A = np.vstack([X, Xo]); B = np.concatenate([F, Fo])
    idx = np.argsort(B)[:n]
    return A[idx].copy(), B[idx].copy()


def obl_jump(P, X, F, rng, jr=0.3):
    """Generation jumping (Rahnamayan et al., 2008) with dynamic bounds."""
    if rng.random() >= jr:
        return X, F
    a, b = X.min(0), X.max(0)
    Xo = P.clip(a + b - X)
    Fo = P.evaluate(Xo)
    A = np.vstack([X, Xo]); B = np.concatenate([F, Fo])
    idx = np.argsort(B)[:len(X)]
    return A[idx].copy(), B[idx].copy()


def obl_jump_half(P, X, F, rng, jr=0.1):
    """Generation jumping applied to the worse half of the population only;
    an opposite point replaces its parent only if it is better."""
    if rng.random() >= jr:
        return X, F
    w = np.argsort(F)[len(F) // 2:]
    a, b = X.min(0), X.max(0)
    Xo = P.clip(a + b - X[w])
    Fo = P.evaluate(Xo)
    imp = Fo < F[w]
    X[w[imp]] = Xo[imp]; F[w[imp]] = Fo[imp]
    return X, F


def levy_roam(P, X, F, rng, k=2, scale=0.01):
    """k Levy flights around the current best; a flight that beats the
    worst member replaces it."""
    tau = P.tau
    for _ in range(k):
        b = int(np.argmin(F))
        xn = P.clip(X[b] + scale * (1 - tau) * (P.ub - P.lb) * levy(rng, P.dim))
        fn = P(xn)
        w = int(np.argmax(F))
        if fn < F[w]:
            X[w], F[w] = xn, fn
    return X, F


def init_pop(P, n, rng):
    X = P.init(n, rng)
    return X, P.evaluate(X)


def greedy(P, X, F, i, xn):
    xn = P.clip(xn)
    fn = P(xn)
    if fn < F[i]:
        X[i], F[i] = xn, fn
    return fn
