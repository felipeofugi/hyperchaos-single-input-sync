"""Caracterização dinâmica e espectral dos dois sistemas e escolha da escala
de tempo do sistema proposto.

Critério de comparação justa: os dois transmissores ocupam a MESMA banda de
canal. O esquema de referência usa F = 60; escolhe-se F_prop de modo que o
sinal de sincronização do sistema proposto (x2) tenha a mesma frequência de
90% de potência (f90) que o sinal de sincronização da referência (x1).

Saída: data/jamming/escala.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelos import simulate, lyapunov, P_PROP, P_GUL
import comunicacao as cm

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(AQUI, "..", "..", "data", "jamming")
os.makedirs(DADOS, exist_ok=True)
F_GUL = 60.0


def livre(sysid, x0, p, h, T, ttr):
    """Trajetória livre (sem controle, sem perturbação) em tempo nativo."""
    z0 = np.concatenate([x0, x0])
    ns = int((T + ttr) / h)
    t, X, _, _, _ = simulate(sysid, z0, p, p, 1.0, 0.0, 0.0, h, ns, np.zeros(1), np.zeros(1),
                             np.zeros(1), 0, np.array([0.0, 1.0, 1.0]), 1e9, 1)
    k = int(ttr / h)
    return t[k:] - t[k], X[k:]


def kaplan_yorke(le):
    le = np.sort(le)[::-1]
    c = np.cumsum(le)
    j = np.max(np.nonzero(c >= 0)[0])
    return float(j + 1 + c[j] / abs(le[j + 1]))


def main():
    res = {}
    casos = [("prop", 0, np.array([0.1, 0.2, 0.3, 0.1]), P_PROP, 2.5e-4, 3000.0, 100.0, 200.0),
             ("gul", 1, np.ones(6), P_GUL, 2e-3, 10000.0, 1000.0, 500.0)]
    for nome, sid, x0, p, h, Tle, Ttraj, ttr in casos:
        le = lyapunov(sid, x0, p, h, ttr, Tle)
        t, X = livre(sid, x0, p, h, Ttraj, ttr)
        info = dict(lyap=le.tolist(), soma=float(le.sum()), dky=kaplan_yorke(le),
                    n_positivos=int(np.sum(le > 1e-3)),
                    media=X.mean(0).tolist(), std=X.std(0).tolist(),
                    min=X.min(0).tolist(), max=X.max(0).tolist(),
                    f90_nativo=[cm.espectro_f90(X[:, j], h) for j in range(X.shape[1])])
        res[nome] = info
        print(nome, "LE", np.round(le, 4), "D_KY %.3f" % info["dky"])
        print("   std", np.round(info["std"], 3), " f90 nativo", np.round(info["f90_nativo"], 3))
    # escala do proposto: f90(x2, proposto) * F_prop = f90(x1, Gularte) * 60
    f90_ref = res["gul"]["f90_nativo"][0] * F_GUL
    F_prop = f90_ref / res["prop"]["f90_nativo"][1]
    res["F_gul"] = F_GUL
    res["F_prop"] = float(F_prop)
    res["f90_canal_sinc_Hz"] = float(f90_ref)
    for nome, F in [("prop", F_prop), ("gul", F_GUL)]:
        res[nome]["F"] = float(F)
        res[nome]["f90_Hz"] = [f * F for f in res[nome]["f90_nativo"]]
        res[nome]["lyap_por_s"] = [l * F for l in res[nome]["lyap"]]
        res[nome]["lambda1_por_ciclo"] = res[nome]["lyap"][0] / res[nome]["f90_nativo"][0 if nome == "gul" else 1]
    print("F_prop = %.4f  (f90 do canal de sincronização = %.2f Hz)" % (F_prop, f90_ref))
    print("lambda1 (1/s): prop %.3f   gul %.3f" % (res["prop"]["lyap_por_s"][0], res["gul"]["lyap_por_s"][0]))
    print("f90 (Hz) prop", np.round(res["prop"]["f90_Hz"], 2), " gul", np.round(res["gul"]["f90_Hz"], 2))
    with open(os.path.join(DADOS, "escala.json"), "w") as fo:
        json.dump(res, fo, indent=1)


if __name__ == "__main__":
    main()
