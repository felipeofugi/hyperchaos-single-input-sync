"""Calibra a reimplementação do esquema de Gularte et al. (2026) contra a
Tabela 3 do artigo (análise de sensibilidade ao ganho, mesma mensagem).

O artigo não diz se as perturbações e o controle entram dentro ou fora do fator
de escala F = 60. Testam-se as quatro combinações e escolhe-se a que reproduz
melhor max|u(t)| (o pico no transitório depende fortemente dessa escolha
quando k é pequeno) e o erro de recuperação RMSE_m.

Saída: data/jamming/calibracao_gularte.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modelos import simulate, P_GUL
import comunicacao as cm

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(AQUI, "..", "..", "data", "jamming")
os.makedirs(DADOS, exist_ok=True)

# Tabela 3 de Gularte et al. (2026): k -> (max|u|, RMSE_m, E_res)
TAB3 = {0.1: (8.582, 91.729, 186.897), 1: (73.458, 38.242, 76.310), 10: (415.971, 1.009, 3.138),
        25: (621.495, 0.967, 2.986), 50: (744.226, 0.953, 2.977), 75: (1057.788, 0.948, 2.994),
        100: (1410.384, 0.946, 3.003), 125: (1762.980, 0.945, 3.008), 150: (2115.576, 0.944, 3.012),
        200: (2820.768, 0.943, 3.016)}
F = 60.0


def roda(k, cfg, seed=0):
    rng = np.random.default_rng(seed)
    n = int(round(cm.T_TOTAL / cm.DT))
    bits = cm.texto_para_bits()
    m, Tb = cm.mensagem_nrz(bits, 1.0)
    jd = 0.1 * rng.standard_normal(n + 1)   # h_c1 = 0.1 W
    jc = 0.5 * rng.standard_normal(n + 1)   # h_c5 = 0.5 W
    z0 = np.concatenate([np.ones(6), 15 * np.ones(6)])
    t, X, Y, U, MH = simulate(1, z0, P_GUL, P_GUL, F, k, 0.0, cm.DT, n, jd, jc, m, 4,
                              np.array(cfg, float), 0.0, 1)
    # métricas com as definições do artigo: e_i = y_i - x_i - h_ci (i = 1, 5)
    E = Y - X
    E[:, 0] -= jd[: len(t)]
    E[:, 4] -= jc[: len(t)]
    fim = t >= t[-1] - 0.1
    eres = float(np.max(np.linalg.norm(E[fim], axis=1)))
    ss = t >= cm.T_TRANS
    rmse_m = float(np.sqrt(np.mean((MH[ss] - m[: len(t)][ss]) ** 2)))
    bh = cm.decodifica(t, MH, len(bits), Tb, "amostra")
    return dict(umax=float(np.max(np.abs(U))), rmse_m=rmse_m, eres=eres,
                ber=[cm.ber(bits, bh, Tb, 0, 0.4), cm.ber(bits, bh, Tb, 0.4), cm.ber(bits, bh, Tb)],
                texto=cm.bits_para_texto(bh))


def main():
    out = {}
    for cfg in [(1, 1, 1), (1, 0, 1), (1, 1, 0), (1, 0, 0)]:
        chave = "dist_%s_u_%s" % ("dentro" if cfg[1] else "fora", "dentro" if cfg[2] else "fora")
        linhas = {}
        err = []
        for k, (umax_ref, rm_ref, er_ref) in TAB3.items():
            r = roda(k, cfg)
            linhas[str(k)] = r
            err.append(abs(np.log(r["umax"] / umax_ref)))
            print(f"{chave:22s} k={k:6.1f}  max|u| {r['umax']:9.2f} (artigo {umax_ref:9.2f})  "
                  f"RMSE_m {r['rmse_m']:7.3f} ({rm_ref:7.3f})  Eres {r['eres']:7.3f} ({er_ref:7.3f})  "
                  f"BER {np.round(r['ber'], 3)}  '{r['texto']}'")
        out[chave] = dict(cfg=cfg, por_k=linhas, erro_log_umax=float(np.mean(err)))
        print(f"   -> erro médio |log(max|u|/artigo)| = {np.mean(err):.3f}\n")
    melhor = min(out, key=lambda c: out[c]["erro_log_umax"])
    out["escolhida"] = melhor
    print("Interpretação escolhida:", melhor)
    with open(os.path.join(DADOS, "calibracao_gularte.json"), "w") as fo:
        json.dump(out, fo, indent=1)


if __name__ == "__main__":
    main()
