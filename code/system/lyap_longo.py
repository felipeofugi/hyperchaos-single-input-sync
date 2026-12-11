"""Espectro de Lyapunov do sistema proposto: 3 condições iniciais, T = 1e4 u.t.
(RK4 no sistema + equação variacional, Gram-Schmidt a cada passo).
Saída: data/system/lyap_longo.json (valores finais e histórico das médias)."""
import json, os, sys
import numpy as np
from numba import njit
from multiprocessing import Pool
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, "..", "jamming"))
from modelos import _var_rhs, P_PROP

@njit(cache=True)
def lyap_hist(x0, p, h, ttr, T, dt_hist):
    n = 4; M = n + n * n
    s = np.zeros(M)
    for i in range(n):
        s[i] = x0[i]; s[n + i * n + i] = 1.0
    k1 = np.zeros(M); k2 = np.zeros(M); k3 = np.zeros(M); k4 = np.zeros(M); tmp = np.zeros(M)
    fx = np.zeros(n); J = np.zeros((n, n)); acc = np.zeros(n)
    ntr = int(ttr / h); nT = int(T / h); every = int(dt_hist / h)
    hist = np.zeros((nT // every, n + 1)); ih = 0
    for it in range(ntr + nT):
        _var_rhs(0, s, p, n, k1, fx, J)
        for j in range(M): tmp[j] = s[j] + 0.5 * h * k1[j]
        _var_rhs(0, tmp, p, n, k2, fx, J)
        for j in range(M): tmp[j] = s[j] + 0.5 * h * k2[j]
        _var_rhs(0, tmp, p, n, k3, fx, J)
        for j in range(M): tmp[j] = s[j] + h * k3[j]
        _var_rhs(0, tmp, p, n, k4, fx, J)
        for j in range(M): s[j] += h / 6.0 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
        for q in range(n):
            o = n + q * n
            for r in range(q):
                orr = n + r * n
                d = 0.0
                for i in range(n): d += s[o + i] * s[orr + i]
                for i in range(n): s[o + i] -= d * s[orr + i]
            nr = 0.0
            for i in range(n): nr += s[o + i] * s[o + i]
            nr = np.sqrt(nr)
            for i in range(n): s[o + i] /= nr
            if it >= ntr: acc[q] += np.log(nr)
        if it >= ntr and (it - ntr + 1) % every == 0 and ih < hist.shape[0]:
            tt = (it - ntr + 1) * h
            hist[ih, 0] = tt
            for q in range(n): hist[ih, q + 1] = acc[q] / tt
            ih += 1
    return acc / T, hist

def roda(x0):
    le, hist = lyap_hist(np.array(x0), P_PROP, 2.5e-4, 200.0, 1.0e4, 10.0)
    return le.tolist(), hist.tolist()

if __name__ == "__main__":
    CIs = [[0.1, 0.2, 0.3, 0.1], [-1.0, 3.0, 50.0, 5.0], [0.5, -2.0, 120.0, 15.0]]
    with Pool(3) as pool:
        res = pool.map(roda, CIs)
    les = np.array([r[0] for r in res])
    for ci, le in zip(CIs, les):
        print(ci, np.round(le, 4), "soma %.4f" % le.sum())
    m, sd = les.mean(0), les.std(0, ddof=1)
    dky = 3 + (m[0] + m[1] + m[2]) / abs(m[3])
    print("média", np.round(m, 4), "dp", np.round(sd, 4), "D_KY %.3f" % dky)
    out = dict(cis=CIs, les=les.tolist(), media=m.tolist(), dp=sd.tolist(), dky=float(dky),
               hist=res[0][1], h=2.5e-4, ttr=200.0, T=1.0e4)
    json.dump(out, open(os.path.join(AQUI, "..", "..", "data", "system", "lyap_longo.json"), "w"))
