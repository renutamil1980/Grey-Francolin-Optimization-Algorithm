"""Eight constrained engineering design problems (static penalty handling).

Each entry: (objective, constraints g(x) <= 0, lb, ub, repair) where repair
maps a continuous vector onto the problem's discrete variables (if any).
The penalised objective is f(x) + 1e6 * sum(max(0, g_i(x))^2) +
1e3 * (number of violated constraints).
"""
import numpy as np

PEN = 1e6


def _pen(f, g):
    v = np.maximum(0.0, np.asarray(g, float))
    return f + PEN * np.sum(v ** 2) + 1e3 * np.count_nonzero(v > 1e-9)


# 1 ---------------------------------------------------------- pressure vessel
def pv_f(x):
    Ts, Th, R, L = x
    return 0.6224 * Ts * R * L + 1.7781 * Th * R ** 2 + 3.1661 * Ts ** 2 * L + 19.84 * Ts ** 2 * R


def pv_g(x):
    Ts, Th, R, L = x
    return [-Ts + 0.0193 * R, -Th + 0.00954 * R,
            -np.pi * R ** 2 * L - 4 / 3 * np.pi * R ** 3 + 1296000, L - 240]


# 2 -------------------------------------------------------------- welded beam
def wb_f(x):
    h, l, t, b = x
    return 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)


def wb_g(x):
    h, l, t, b = x
    Pf, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tmax, smax, dmax = 13600.0, 30000.0, 0.25
    tp = Pf / (np.sqrt(2) * h * l)
    M = Pf * (L + l / 2)
    R = np.sqrt(l ** 2 / 4 + ((h + t) / 2) ** 2)
    J = 2 * (np.sqrt(2) * h * l * (l ** 2 / 12 + ((h + t) / 2) ** 2))
    tpp = M * R / J
    tau = np.sqrt(tp ** 2 + 2 * tp * tpp * l / (2 * R) + tpp ** 2)
    sig = 6 * Pf * L / (b * t ** 2)
    dlt = 4 * Pf * L ** 3 / (E * t ** 3 * b)
    Pc = 4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36) / L ** 2 * (1 - t / (2 * L) * np.sqrt(E / (4 * G)))
    return [tau - tmax, sig - smax, h - b,
            0.10471 * h ** 2 + 0.04811 * t * b * (14 + l) - 5.0,
            0.125 - h, dlt - dmax, Pf - Pc]


# 3 ----------------------------------------------------------- three-bar truss
def tb_f(x):
    return (2 * np.sqrt(2) * x[0] + x[1]) * 100.0


def tb_g(x):
    x1, x2 = x; P = s = 2.0
    d = np.sqrt(2) * x1 ** 2 + 2 * x1 * x2
    return [(np.sqrt(2) * x1 + x2) / d * P - s, x2 / d * P - s, 1 / (np.sqrt(2) * x2 + x1) * P - s]


# 4 ------------------------------------------------------- compound gear train
def gt_f(x):
    x = np.round(x)
    return (1 / 6.931 - (x[2] * x[1]) / (x[0] * x[3])) ** 2


# 5 ----------------------------------------------------------- cantilever beam
def cb_f(x):
    return 0.06224 * np.sum(x)


def cb_g(x):
    return [61 / x[0] ** 3 + 27 / x[1] ** 3 + 19 / x[2] ** 3 + 7 / x[3] ** 3 + 1 / x[4] ** 3 - 1]


# 6 ------------------------------------------- tension / compression spring
def sp_f(x):
    d, D, N = x
    return (N + 2) * D * d ** 2


def sp_g(x):
    d, D, N = x
    return [1 - D ** 3 * N / (71785 * d ** 4),
            (4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4)) + 1 / (5108 * d ** 2) - 1,
            1 - 140.45 * d / (D ** 2 * N), (D + d) / 1.5 - 1]


# 7 ------------------------------------------------------------ speed reducer
def sr_f(x):
    x = x.copy(); x[2] = np.round(x[2])
    x1, x2, x3, x4, x5, x6, x7 = x
    return (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
            - 1.508 * x1 * (x6 ** 2 + x7 ** 2) + 7.4777 * (x6 ** 3 + x7 ** 3)
            + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))


def sr_g(x):
    x = x.copy(); x[2] = np.round(x[2])
    x1, x2, x3, x4, x5, x6, x7 = x
    return [27 / (x1 * x2 ** 2 * x3) - 1, 397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1,
            1.93 * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1, 1.93 * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1,
            np.sqrt((745 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110 * x6 ** 3) - 1,
            np.sqrt((745 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85 * x7 ** 3) - 1,
            x2 * x3 / 40 - 1, 5 * x2 / x1 - 1, x1 / (12 * x2) - 1,
            (1.5 * x6 + 1.9) / x4 - 1, (1.1 * x7 + 1.9) / x5 - 1]


# 8 ----------------------------------------------------------- car side impact
def _snap_car(x):
    x = x.copy()
    for k in (7, 8):
        x[k] = 0.192 if abs(x[k] - 0.192) < abs(x[k] - 0.345) else 0.345
    return x


def ci_f(x):
    x = _snap_car(x)
    return (1.98 + 4.90 * x[0] + 6.67 * x[1] + 6.98 * x[2] + 4.01 * x[3]
            + 1.78 * x[4] + 2.73 * x[6])


def ci_g(x):
    x = _snap_car(x)
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11 = x
    return [1.16 - 0.3717 * x2 * x4 - 0.00931 * x2 * x10 - 0.484 * x3 * x9 + 0.01343 * x6 * x10 - 1,
            46.36 - 9.9 * x2 - 12.9 * x1 * x8 + 0.1107 * x3 * x10 - 32,
            33.86 + 2.95 * x3 + 0.1792 * x10 - 5.057 * x1 * x2 - 11.0 * x2 * x8 - 0.0215 * x5 * x10
            - 9.98 * x7 * x8 + 22.0 * x8 * x9 - 32,
            28.98 + 3.818 * x3 - 4.2 * x1 * x2 + 0.0207 * x5 * x10 + 6.63 * x6 * x9 - 7.7 * x7 * x8
            + 0.32 * x9 * x10 - 32,
            0.261 - 0.0159 * x1 * x2 - 0.188 * x1 * x8 - 0.019 * x2 * x7 + 0.0144 * x3 * x5
            + 0.0008757 * x5 * x10 + 0.08045 * x6 * x9 + 0.00139 * x8 * x11 + 0.00001575 * x10 * x11 - 0.32,
            0.214 + 0.00817 * x5 - 0.131 * x1 * x8 - 0.0704 * x1 * x9 + 0.03099 * x2 * x6
            - 0.018 * x2 * x7 + 0.0208 * x3 * x8 + 0.121 * x3 * x9 - 0.00364 * x5 * x6
            + 0.0007715 * x5 * x10 - 0.0005354 * x6 * x10 + 0.00121 * x8 * x11 + 0.00184 * x9 * x10
            - 0.02 * x2 ** 2 - 0.32,
            0.74 - 0.61 * x2 - 0.163 * x3 * x8 + 0.001232 * x3 * x10 - 0.166 * x7 * x9 + 0.227 * x2 ** 2 - 0.32,
            4.72 - 0.5 * x4 - 0.19 * x2 * x3 - 0.0122 * x4 * x10 + 0.009325 * x6 * x10 + 0.000191 * x11 ** 2 - 4,
            10.58 - 0.674 * x1 * x2 - 1.95 * x2 * x8 + 0.02054 * x3 * x10 - 0.0198 * x4 * x10
            + 0.028 * x6 * x10 - 9.9,
            16.45 - 0.489 * x3 * x7 - 0.843 * x5 * x6 + 0.0432 * x9 * x10 - 0.0556 * x9 * x11
            - 0.000786 * x11 ** 2 - 15.7]


PROBLEMS = {
    'Pressure vessel': (pv_f, pv_g, [0, 0, 10, 10], [99, 99, 200, 200], ['Ts', 'Th', 'R', 'L']),
    'Welded beam': (wb_f, wb_g, [0.1, 0.1, 0.1, 0.1], [2, 10, 10, 2], ['h', 'l', 't', 'b']),
    'Three-bar truss': (tb_f, tb_g, [0, 0], [1, 1], ['A1', 'A2']),
    'Gear train': (gt_f, None, [12] * 4, [60] * 4, ['Ta', 'Tb', 'Td', 'Tf']),
    'Cantilever beam': (cb_f, cb_g, [0.01] * 5, [100] * 5, ['x1', 'x2', 'x3', 'x4', 'x5']),
    'Tension/compression spring': (sp_f, sp_g, [0.05, 0.25, 2], [2, 1.3, 15], ['d', 'D', 'N']),
    'Speed reducer': (sr_f, sr_g, [2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0], [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5],
                      ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7']),
    'Car side impact': (ci_f, ci_g, [0.5] * 7 + [0.192, 0.192, -30, -30], [1.5] * 7 + [0.345, 0.345, 30, 30],
                        ['x%d' % i for i in range(1, 12)]),
}


def penalised(name):
    f, g, lb, ub, _ = PROBLEMS[name]
    if g is None:
        return f, np.array(lb, float), np.array(ub, float)
    return (lambda x: _pen(f(x), g(x))), np.array(lb, float), np.array(ub, float)


def report(name, x):
    """Return (raw objective, max constraint violation, x as used)."""
    f, g, _, _, _ = PROBLEMS[name]
    x = np.asarray(x, float).copy()
    if name == 'Gear train':
        x = np.round(x)
    if name == 'Speed reducer':
        x[2] = np.round(x[2])
    if name == 'Car side impact':
        x = _snap_car(x)
    viol = 0.0 if g is None else float(np.max(np.maximum(0, g(x))))
    return float(f(x)), viol, x
