"""Multistability of the family (Sec. II-C): (k, d) = (3.5, 1.25), r = 22, beta = -10.

Lyapunov spectrum (Benettin method, RK4 with h = 2.5e-4, QR reorthonormalization every
10 steps, transient 300, averaging time 500) from 40 random initial conditions in the box
x1 in [-3, 3], x2 in [-20, 20], x3 in [0, 250], x4 in [-10, 30] (seed 12345). Each run is
classified as hyperchaotic (lambda_2 > 0.05), chaotic (lambda_1 > 0.05) or regular.

Output: data/system/multistability.json
Usage:  python multistability.py [k d N]
"""
import sys, json, os
from collections import Counter
from multiprocessing import Pool
import numpy as np
from numba import njit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "system", "multistability.json")

a, b, c, h, m, n = 16.0, 0.5, 10.0, 6.0, 18.0, 5.0
r, be = 22.0, -10.0


@njit(cache=True)
def rhs(x, k, d, out):
    g = h / b * k
    out[0] = -a*x[0] + b*x[1]*x[2] - k*x[1]*x[3]
    out[1] = c*x[1] - h*x[0]*x[2] + r*x[3]
    out[2] = m*x[1]*x[1] - n*x[2]
    out[3] = -d*x[3] + g*x[0]*x[1] + be*x[1]


@njit(cache=True)
def jac(x, k, d, J):
    g = h / b * k
    J[0, 0] = -a;        J[0, 1] = b*x[2] - k*x[3]; J[0, 2] = b*x[1]; J[0, 3] = -k*x[1]
    J[1, 0] = -h*x[2];   J[1, 1] = c;               J[1, 2] = -h*x[0]; J[1, 3] = r
    J[2, 0] = 0.0;       J[2, 1] = 2*m*x[1];        J[2, 2] = -n;     J[2, 3] = 0.0
    J[3, 0] = g*x[1];    J[3, 1] = g*x[0] + be;     J[3, 2] = 0.0;    J[3, 3] = -d


@njit(cache=True)
def f_ext(z, k, d, out):
    # z = [x (4), Y (16, coluna a coluna)]
    x = z[:4]
    tmp = np.empty(4)
    rhs(x, k, d, tmp)
    out[:4] = tmp
    J = np.empty((4, 4))
    jac(x, k, d, J)
    for j in range(4):
        for i in range(4):
            s = 0.0
            for l in range(4):
                s += J[i, l] * z[4 + 4*j + l]
            out[4 + 4*j + i] = s


@njit(cache=True)
def rk4(z, k, d, dt):
    k1 = np.empty_like(z); k2 = np.empty_like(z); k3 = np.empty_like(z); k4 = np.empty_like(z)
    f_ext(z, k, d, k1)
    f_ext(z + 0.5*dt*k1, k, d, k2)
    f_ext(z + 0.5*dt*k2, k, d, k3)
    f_ext(z + dt*k3, k, d, k4)
    return z + dt/6.0*(k1 + 2*k2 + 2*k3 + k4)


@njit(cache=True)
def run(x0, k, d, dt, ttrans, tavg, renorm):
    z = np.zeros(20)
    z[:4] = x0
    for j in range(4):
        z[4 + 4*j + j] = 1.0
    ntr = int(ttrans/dt)
    for _ in range(ntr):
        z = rk4(z, k, d, dt)
        if not np.isfinite(z[0]) or abs(z[2]) > 1e7:
            return np.full(4, np.nan), np.full(3, np.nan)
        # mantém a base ortonormal durante o transiente
        if _ % renorm == 0:
            Y = z[4:].reshape(4, 4).T.copy()
            Qm, Rm = np.linalg.qr(Y)
            z[4:] = Qm.T.copy().reshape(16)
    s = np.zeros(4)
    nav = int(tavg/dt)
    x2max = -1e300; x3sum = 0.0
    for it in range(nav):
        z = rk4(z, k, d, dt)
        if z[1] > x2max:
            x2max = z[1]
        x3sum += z[2]
        if (it + 1) % renorm == 0:
            Y = z[4:].reshape(4, 4).T.copy()
            Qm, Rm = np.linalg.qr(Y)
            for i in range(4):
                s[i] += np.log(abs(Rm[i, i]))
            z[4:] = Qm.T.copy().reshape(16)
    le = s / (nav*dt)
    return np.sort(le)[::-1], np.array([x2max, x3sum/nav, z[3]])


def _um(arg):
    x0, k, d = arg
    le, st = run(np.array(x0), k, d, 2.5e-4, 300.0, 500.0, 10)
    cls = "diverged" if not np.isfinite(le[0]) else ("hyperchaotic" if le[1] > 0.05 else ("chaotic" if le[0] > 0.05 else "regular"))
    return dict(x0=list(x0), le=le.tolist(), x2max=float(st[0]), x3mean=float(st[1]), cls=cls)


if __name__ == "__main__":
    k, d = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (3.5, 1.25)
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    rng = np.random.default_rng(12345)
    ics = [[rng.uniform(-3, 3), rng.uniform(-20, 20), rng.uniform(0, 250), rng.uniform(-10, 30)] for _ in range(N)]
    with Pool() as pool:
        res = pool.map(_um, [(x0, k, d) for x0 in ics])
    for i, r_ in enumerate(res):
        print("%2d %-12s lambda = %s  max x2 = %.2f  <x3> = %.1f" % (i, r_["cls"], np.round(r_["le"], 3), r_["x2max"], r_["x3mean"]))
    cnt = Counter(r_["cls"] for r_ in res)
    print("summary:", dict(cnt))
    with open(OUT, "w") as fo:
        json.dump(dict(k=k, d=d, r=22.0, beta=-10.0, N=N, counts=dict(cnt), runs=res), fo, indent=1)
