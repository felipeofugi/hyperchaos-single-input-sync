"""Cenários ilustrativos com o jamming de referência (SJR ~ 39 dB).

A. Protocolo original de Gularte et al.: mensagem a partir de t = 0, sem
   preâmbulo, CI x_i(0) = 1, y_i(0) = 15, jamming gaussiano.
B. Com preâmbulo de 4 s e CI aleatória (mestre no atrator): regime em que se
   compara a mitigação do jamming propriamente dita. Também se mede a
   distribuição do tempo de aquisição (NMC CIs aleatórias, sem mensagem
   relevante: usa-se a mesma simulação).

Saídas: data/jamming/cenario.json e data/jamming/cenario_series.npz
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cenario as ce
import comunicacao as cm

T_PRE = 4.0
SEED_B = 7
NMC = 40


def _acq(arg):
    nome, seed = arg
    r = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, seed, "aleatoria")
    return nome, r["t_acq"], r["integra"]["ber_total"]


def resumo(r):
    return dict(integra=r["integra"], amostra=r["amostra"], nrmse_msg=r["nrmse_msg"],
                t_acq=r["t_acq"], sinc={k: v for k, v in r["sinc"].items()})


def main():
    out = {"sjr_ref": [ce.SJR_REF_D, ce.SJR_REF_C],
           "amp": {n: ce.SIS[n]["amp"] for n in ce.SIS},
           "F": {n: ce.SIS[n]["F"] for n in ce.SIS},
           "ganhos": {n: [ce.SIS[n]["k1"], ce.SIS[n]["k3"]] for n in ce.SIS}}
    series = {}
    for nome in ce.SIS:
        ra = ce.transmite(nome, 0.0, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, 0, "artigo", guarda=True)
        rb = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, SEED_B, "aleatoria", guarda=True)
        out[nome] = dict(A=resumo(ra), B=resumo(rb))
        for tag, r in (("A", ra), ("B", rb)):
            S = r["serie"]; s = ce.SIS[nome]; c = s["carrier"]; d = s["drive"]
            dec = 10
            series[f"{nome}_{tag}_t"] = S["t"][::dec]
            series[f"{nome}_{tag}_xd"] = S["X"][::dec, d]
            series[f"{nome}_{tag}_yd"] = S["Y"][::dec, d]
            series[f"{nome}_{tag}_jd"] = S["jd"][::dec]
            series[f"{nome}_{tag}_ec"] = (S["Y"][::dec, c] - S["X"][::dec, c]) / s["amp"]
            series[f"{nome}_{tag}_s"] = (S["X"][::dec, c] + S["m"][::dec] + S["jc"][::dec])
            series[f"{nome}_{tag}_m"] = S["m"][::dec] / s["amp"]
            series[f"{nome}_{tag}_mh"] = S["MH"][::dec] / s["amp"]
            series[f"{nome}_{tag}_u"] = S["U"][::dec]
            # mensagem recuperada após integra-e-descarta (um valor por bit)
            tp = T_PRE if tag == "B" else 0.0
            w = (S["t"] >= tp - 1e-12) & (S["t"] < tp + cm.T_TOTAL - 1e-12)
            k = np.minimum(((S["t"][w] - tp) / S["Tb"]).astype(int), len(S["bits"]) - 1)
            media = np.bincount(k, weights=S["MH"][w], minlength=len(S["bits"])) / np.bincount(k, minlength=len(S["bits"]))
            series[f"{nome}_{tag}_bitmedia"] = media / s["amp"]
            series[f"{nome}_{tag}_bits"] = S["bits"]
        print(f"{nome}: A '{ra['integra']['texto']}' BER {ra['integra']['ber_trans']:.3f}/{ra['integra']['ber_reg']:.3f}/"
              f"{ra['integra']['ber_total']:.3f} (amostra {ra['amostra']['ber_trans']:.3f}/{ra['amostra']['ber_reg']:.3f}) "
              f"Tacq {ra['t_acq']:.3f}")
        print(f"      B '{rb['integra']['texto']}' BER {rb['integra']['ber_total']:.3f} (amostra {rb['amostra']['ber_total']:.3f}) "
              f"Tacq {rb['t_acq']:.3f} NRMSE msg {rb['nrmse_msg']:.3f}")
    with Pool() as pool:
        acq = pool.map(_acq, [(n, 5000 + j) for n in ce.SIS for j in range(NMC)])
    for nome in ce.SIS:
        ta = np.array([a for (n, a, _) in acq if n == nome])
        bb = np.array([b for (n, _, b) in acq if n == nome])
        out[nome]["acq"] = dict(t=ta.tolist(), mediana=float(np.nanmedian(ta)),
                                p10=float(np.nanpercentile(ta, 10)), p90=float(np.nanpercentile(ta, 90)),
                                nao_adquiriu=int(np.sum(np.isnan(ta))), ber_msg=float(np.mean(bb)))
        q = out[nome]["acq"]
        print(f"{nome}: Tacq mediana {q['mediana']:.3f} s [p10 {q['p10']:.3f}, p90 {q['p90']:.3f}] "
              f"sem aquisição {q['nao_adquiriu']}/{NMC}; BER médio {q['ber_msg']:.4f}")
    with open(os.path.join(ce.DADOS, "cenario.json"), "w") as fo:
        json.dump(out, fo, indent=1, default=float)
    np.savez_compressed(os.path.join(ce.DADOS, "cenario_series.npz"), **series)


if __name__ == "__main__":
    main()
