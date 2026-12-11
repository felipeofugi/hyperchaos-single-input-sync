"""Sufficient gains of Theorem 2 with the rigorous master box of Theorem 1 (Remark 2, item 3).

Same formulas as theory3.py (condition (C2) via the Schur complement and (C1)),
with M = (M1, M2, M3, M4) taken from data/absorbing/regions_best.json instead of
the numerical design box, and p3 optimized on a logarithmic grid above its lower limit.

Output: data/sync/rigorous_gain.json
"""
import json, os
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(AQUI, "..", "..", "data")

a, b, c, h, m, n = 16, 0.5, 10, 6, 18, 5
k, r, be, d = 3.7, 22, -10, 1.3
g = h / b * k
thc = 0.25
p1 = h / b

R = json.load(open(os.path.join(DATA, "absorbing", "regions_best.json")))
M1, M2, M3, M4 = R["M1"], R["M2"], R["M3"], R["M4"]
G1 = p1 * k * M4
G4 = g * M1 + abs(r + be)


def K1min(p3):
    G3 = 2 * m * p3 * M2 + h * M1
    Q0 = np.array([[a * p1, -G1 / 2, -h * M2 / 2, 0],
                   [-G1 / 2, -c, -G3 / 2, -G4 / 2],
                   [-h * M2 / 2, -G3 / 2, (1 - thc) * n * p3, 0],
                   [0, -G4 / 2, 0, d]])
    idx = [0, 2, 3]
    Qr = Q0[np.ix_(idx, idx)]
    if np.linalg.eigvalsh(Qr)[0] <= 0:
        return np.inf
    gv = Q0[1, idx]
    return c + gv @ np.linalg.solve(Qr, gv)


p3lim = (h * M2 / 2) ** 2 / (a * p1 * (1 - thc) * n)
ps = np.geomspace(p3lim * 1.0001, p3lim * 100, 20000)
ks = np.array([K1min(p) for p in ps])
i = int(np.argmin(ks))
out = dict(M=[M1, M2, M3, M4], p3lim=p3lim, p3=float(ps[i]), K1min=float(ks[i]),
           K3min=float(8 / 3 * m ** 2 * ps[i] / (thc * n)), theta=thc)
print("rigorous box M = (%.1f, %.1f, %.4g, %.1f)" % tuple(out["M"]))
print("p3 > %.4g ; optimum p3 = %.4g ; kappa1* = %.3g ; kappa3 >= %.3g" % (p3lim, out["p3"], out["K1min"], out["K3min"]))
json.dump(out, open(os.path.join(DATA, "sync", "rigorous_gain.json"), "w"), indent=1)
