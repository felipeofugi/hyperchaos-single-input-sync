"""Equilibria of the proposed system and eigenvalues of the Jacobian (Table I).

Setting dx/dt = 0 gives x3 = (m/n) x2^2 and x4 = x2 ((h/b) k x1 + beta) / d. The
first equation is then linear in x1, and the second gives x2 * P(x2) = 0, where
P is a quartic polynomial. The real roots of P give the nontrivial equilibria.

Output: data/system/equilibria.json
"""
import json, os
import numpy as np
import sympy as sp

AQUI = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(AQUI, "..", "..", "data", "system", "equilibria.json")

a, b, c, h, m, n = 16, sp.Rational(1, 2), 10, 6, 18, 5
k, r, be, d = sp.Rational(37, 10), 22, -10, sp.Rational(13, 10)
g = h / b * k
x1, x2 = sp.symbols("x1 x2", real=True)
x3 = m / n * x2**2
x4 = x2 * (g * x1 + be) / d
X1 = sp.solve(sp.Eq(-a * x1 + b * x2 * x3 - k * x2 * x4, 0), x1)[0]
num = sp.numer(sp.together((c * x2 - h * x1 * x3 + r * x4).subs(x1, X1)))
poly = sp.Poly(sp.cancel(num / x2), x2)
print("x2 * P(x2) = 0 with P of degree", poly.degree())

roots = [0.0] + sorted(float(sp.re(z)) for z in sp.Poly(poly, x2).nroots(n=30) if abs(sp.im(z)) < 1e-20)
fn = sp.lambdify(x2, [X1, x2, x3, x4.subs(x1, X1)])


def jac(x):
    af, bf, hf, kf, rf, bef, df = 16.0, 0.5, 6.0, 3.7, 22.0, -10.0, 1.3
    gf = hf / bf * kf
    return np.array([[-af, bf * x[2] - kf * x[3], bf * x[1], -kf * x[1]],
                     [-hf * x[2], 10.0, -hf * x[0], rf],
                     [0.0, 36.0 * x[1], -5.0, 0.0],
                     [gf * x[1], gf * x[0] + bef, 0.0, -df]])


out = []
for i, z in enumerate(roots):
    x = np.array([float(v) for v in fn(z)])
    ev = np.linalg.eigvals(jac(x))
    ev = ev[np.argsort(-ev.real)]
    out.append(dict(name="E%d" % i, x=x.tolist(), eig_re=ev.real.tolist(), eig_im=ev.imag.tolist(),
                    unstable=bool(np.any(ev.real > 0))))
    print("E%d = (%s)  eigenvalues: %s" % (i, ", ".join("%.4g" % v for v in x),
                                          ", ".join("%.4g%+.4gi" % (e.real, e.imag) for e in ev)))
json.dump(dict(real_roots_of_quartic=len(roots) - 1, equilibria=out), open(OUT, "w"), indent=1)
