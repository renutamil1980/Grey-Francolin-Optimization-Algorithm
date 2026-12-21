"""The 32 classical benchmark functions of Yilma & Woldegiorgis (2026), Tables 2-3,
with the same dimensions and ranges.

Two deliberate departures, stated in the manuscripts:
  * F22 (Step 3) uses floor(x_i^2) as in Jamil & Yang (2013); the source table's
    formula |x_i^2| is identical to the Sphere function F21.
  * F23 (Quartic) includes the usual uniform noise rand[0, 1).
SCAL lists the 12 functions used for the 100-D and 1000-D scalability test.
"""
import numpy as np

_rng_noise = np.random.default_rng(12345)


def _i(x):
    return np.arange(1, x.size + 1)


def powell_sum(x): return np.sum(np.abs(x) ** (_i(x) + 1))
def xsy2(x): return np.sum(np.abs(x)) * np.exp(-np.sum(np.sin(x ** 2)))
def qing(x): return np.sum((x ** 2 - _i(x)) ** 2)
def deb1(x): return -np.mean(np.sin(5 * np.pi * x) ** 6)
def xsy4(x): return (np.sum(np.sin(x) ** 2) - np.exp(-np.sum(x ** 2))) * np.exp(-np.sum(np.sin(np.sqrt(np.abs(x))) ** 2))
def salomon(x):
    r = np.sqrt(np.sum(x ** 2)); return 1 - np.cos(2 * np.pi * r) + 0.1 * r
def quintic(x): return np.sum(np.abs(x ** 5 - 3 * x ** 4 + 4 * x ** 3 + 2 * x ** 2 - 10 * x - 4))
def zakharov(x):
    s = np.sum(0.5 * _i(x) * x); return np.sum(x ** 2) + s ** 2 + s ** 4
def rot_hyper_ellipsoid(x): return np.sum(np.cumsum(x ** 2))
def wavy(x): return 1 - np.mean(np.cos(10 * x) * np.exp(-x ** 2 / 2))
def sum_squares(x): return np.sum(_i(x) * x ** 2)
def schwefel221(x): return np.max(np.abs(x))
def csendes(x):
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(x == 0, 0.0, x ** 6 * (2 + np.sin(1 / np.where(x == 0, 1, x))))
    return np.sum(s)
def bent_cigar(x): return x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2)
def brown(x):
    a, b = x[:-1] ** 2, x[1:] ** 2
    return np.sum(a ** (b + 1) + b ** (a + 1))
def bohachevsky(x):
    a, b = x[:-1], x[1:]
    return np.sum(a ** 2 + 2 * b ** 2 - 0.3 * np.cos(3 * np.pi * a) - 0.4 * np.cos(4 * np.pi * b) + 0.7)
def schwefel1(x): return np.sum(x ** 2) ** np.sqrt(np.pi)
def dixon_price(x):
    i = _i(x)[1:]; return (x[0] - 1) ** 2 + np.sum(i * (2 * x[1:] ** 2 - x[:-1]) ** 2)
def alpine1(x): return np.sum(np.abs(x * np.sin(x) + 0.1 * x))
def step2(x): return np.sum((x + 0.5) ** 2)
def sphere(x): return np.sum(x ** 2)
def step3(x): return np.sum(np.floor(x ** 2))
def quartic(x): return np.sum(_i(x) * x ** 4) + _rng_noise.random()
def schwefel222(x):
    a = np.abs(x); return np.sum(a) + np.prod(a)
def schwefel12(x): return np.sum(np.cumsum(x) ** 2)
def exponential(x): return -np.exp(-0.5 * np.sum(x ** 2))
def mishra11(x):
    a = np.abs(x); return (np.mean(a) - np.prod(a) ** (1 / x.size)) ** 2
def rosenbrock(x): return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)
def schwefel220(x): return np.sum(np.abs(x))
def rastrigin(x): return np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x) + 10)
def griewank(x): return np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(_i(x)))) + 1
def ackley(x):
    D = x.size
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(x ** 2) / D)) - np.exp(np.sum(np.cos(2 * np.pi * x)) / D)
            + 20 + np.e)


# (id, name, function, lb, ub, D, type, f_min)
FUNCS = [
    (1, 'Powell sum', powell_sum, -100, 100, 2, 'US', 0),
    (2, "Xin-She Yang's 2", xsy2, -2 * np.pi, 2 * np.pi, 2, 'MN', 0),
    (3, 'Qing', qing, -500, 500, 2, 'MS', 0),
    (4, 'Deb 1', deb1, -1, 1, 2, 'MS', -1),
    (5, 'Xin-She Yang 4', xsy4, -10, 10, 5, 'MN', -1),
    (6, 'Salomon', salomon, -100, 100, 5, 'MN', 0),
    (7, 'Quintic', quintic, -10, 10, 10, 'MS', 0),
    (8, 'Zakharov', zakharov, -5, 10, 10, 'UN', 0),
    (9, 'Rotated hyper-ellipsoid', rot_hyper_ellipsoid, -65, 65, 30, 'UN', 0),
    (10, 'Wavy', wavy, -np.pi, np.pi, 30, 'UN', 0),
    (11, 'Sum squares', sum_squares, -10, 10, 30, 'US', 0),
    (12, 'Schwefel 2.21', schwefel221, -100, 100, 30, 'MS', 0),
    (13, 'Csendes', csendes, -1, 1, 30, 'MS', 0),
    (14, 'Bent cigar', bent_cigar, -100, 100, 30, 'US', 0),
    (15, 'Brown', brown, -1, 4, 30, 'UN', 0),
    (16, 'Bohachevsky', bohachevsky, -15, 15, 30, 'UN', 0),
    (17, 'Schwefel 1', schwefel1, -100, 100, 30, 'US', 0),
    (18, 'Dixon-Price', dixon_price, -10, 10, 30, 'UN', 0),
    (19, 'Alpine 1', alpine1, -10, 10, 30, 'MS', 0),
    (20, 'Step 2', step2, -100, 100, 30, 'US', 0),
    (21, 'Sphere', sphere, -100, 100, 30, 'US', 0),
    (22, 'Step 3', step3, -100, 100, 30, 'US', 0),
    (23, 'Quartic (noise)', quartic, -1.28, 1.28, 30, 'US', 0),
    (24, 'Schwefel 2.22', schwefel222, -100, 100, 30, 'US', 0),
    (25, 'Schwefel 1.2', schwefel12, -100, 100, 30, 'US', 0),
    (26, 'Exponential', exponential, -1, 1, 30, 'MN', -1),
    (27, 'Mishra 11', mishra11, -10, 10, 30, 'MN', 0),
    (28, 'Rosenbrock', rosenbrock, -30, 30, 30, 'MN', 0),
    (29, 'Schwefel 2.20', schwefel220, -100, 100, 30, 'MS', 0),
    (30, 'Rastrigin', rastrigin, -5.12, 5.12, 30, 'MS', 0),
    (31, 'Griewank', griewank, -600, 600, 30, 'MN', 0),
    (32, 'Ackley', ackley, -32, 32, 30, 'MN', 0),
]
BY_ID = {r[0]: r for r in FUNCS}
SCAL = [3, 8, 9, 12, 18, 19, 23, 25, 28, 29, 30, 31]

FORMULA = {
    1: 'Σ|x_i|^(i+1)', 2: '(Σ|x_i|)·exp(−Σ sin(x_i²))', 3: 'Σ(x_i² − i)²', 4: '−(1/D)Σ sin⁶(5πx_i)',
    5: '[Σ sin²(x_i) − e^(−Σx_i²)]·e^(−Σ sin²√|x_i|)', 6: '1 − cos(2π‖x‖) + 0.1‖x‖',
    7: 'Σ|x_i⁵ − 3x_i⁴ + 4x_i³ + 2x_i² − 10x_i − 4|', 8: 'Σx_i² + (Σ0.5ix_i)² + (Σ0.5ix_i)⁴',
    9: 'Σ_i Σ_{j≤i} x_j²', 10: '1 − (1/D)Σ cos(10x_i)·e^(−x_i²/2)', 11: 'Σ i·x_i²', 12: 'max|x_i|',
    13: 'Σ x_i⁶(2 + sin(1/x_i))', 14: 'x_1² + 10⁶Σ_{i≥2} x_i²',
    15: 'Σ (x_i²)^(x_{i+1}²+1) + (x_{i+1}²)^(x_i²+1)',
    16: 'Σ[x_i² + 2x_{i+1}² − 0.3cos(3πx_i) − 0.4cos(4πx_{i+1}) + 0.7]', 17: '(Σx_i²)^√π',
    18: '(x_1 − 1)² + Σ_{i≥2} i(2x_i² − x_{i−1})²', 19: 'Σ|x_i sin x_i + 0.1x_i|', 20: 'Σ(x_i + 0.5)²',
    21: 'Σx_i²', 22: 'Σ⌊x_i²⌋', 23: 'Σ i·x_i⁴ + rand[0,1)', 24: 'Σ|x_i| + Π|x_i|',
    25: 'Σ_i(Σ_{j≤i} x_j)²', 26: '−exp(−0.5Σx_i²)', 27: '[(1/D)Σ|x_i| − (Π|x_i|)^(1/D)]²',
    28: 'Σ[100(x_{i+1} − x_i²)² + (x_i − 1)²]', 29: 'Σ|x_i|', 30: 'Σ[x_i² − 10cos(2πx_i) + 10]',
    31: '(1/4000)Σx_i² − Π cos(x_i/√i) + 1', 32: '−20e^(−0.2√(Σx_i²/D)) − e^(Σcos(2πx_i)/D) + 20 + e',
}


def shifted(fid, D=None, seed=2026):
    """Shifted version f(x - o) of function fid (dimension D, default its own).
    The shift o is drawn once per (fid, D) from U(-0.3h, 0.3h), h = (ub - lb)/2,
    so the optimum keeps its value but moves away from the centre of the box.
    Used to remove the centre bias of the classical suite (Kudela, 2022)."""
    _, _, f, lo, hi, D0, _, fmin = BY_ID[fid]
    D = D or D0
    h = (hi - lo) / 2
    o = np.random.default_rng(seed + 1000 * fid + D).uniform(-0.3 * h, 0.3 * h, D)
    if fid == 15:                      # Brown: keep the optimum inside [-1, 4]
        o = np.clip(o, -0.75, 0.75)
    return (lambda x: f(x - o)), o
