"""Sensibilidade ao ganho dos dois esquemas (análoga à Tabela 3 de Gularte et
al.), com o jamming de referência (SJR ~ 39 dB nos dois canais).

Duas medições por ganho:
  (a) protocolo original: CI do artigo (x=1, y=15), mensagem a partir de t=0;
  (b) Monte Carlo: 10 CIs aleatórias (mestre no atrator), preâmbulo de 4 s,
      métricas em regime.

Saída: data/jamming/ganho.json
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cenario as ce

GANHOS = {"prop": [20, 50, 100, 200, 500, 1000, 2000, 5000],
          "gul": [0.1, 1, 10, 25, 50, 100, 200, 500]}
NMC = 10
T_PRE = 4.0


def _um(arg):
    nome, k, modo, seed = arg
    if modo == "artigo":
        r = ce.transmite(nome, 0.0, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, seed, "artigo", k1=k)
    else:
        r = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, seed, "aleatoria", k1=k)
    return nome, k, modo, seed, r


def main():
    tarefas = []
    for nome, ks in GANHOS.items():
        for k in ks:
            tarefas.append((nome, k, "artigo", 0))
            tarefas += [(nome, k, "mc", 100 + j) for j in range(NMC)]
    with Pool() as pool:
        res = pool.map(_um, tarefas)
    out = {}
    for nome, ks in GANHOS.items():
        out[nome] = []
        s = ce.SIS[nome]
        for k in ks:
            ra = [r for (n_, k_, m_, _, r) in res if n_ == nome and k_ == k and m_ == "artigo"][0]
            rm = [r for (n_, k_, m_, _, r) in res if n_ == nome and k_ == k and m_ == "mc"]
            c = s["carrier"]
            lin = dict(
                k=k,
                artigo=dict(st=ra["sinc"]["st_medio"], nrmse=ra["sinc"]["nrmse_medio"],
                            nrmse_port=ra["sinc"]["nrmse"][c], eres=ra["sinc"]["eres"],
                            umax=ra["sinc"]["umax"], nrmse_msg=ra["nrmse_msg"],
                            ber=ra["integra"], ber_amostra=ra["amostra"]),
                mc=dict(st=float(np.nanmedian([r["sinc"]["st_medio"] for r in rm])),
                        st_nao_assentou=int(np.sum([np.isnan(r["sinc"]["st_medio"]) for r in rm])),
                        nrmse=float(np.mean([r["sinc"]["nrmse_medio"] for r in rm])),
                        nrmse_port=float(np.mean([r["sinc"]["nrmse"][c] for r in rm])),
                        umax=float(np.max([r["sinc"]["umax"] for r in rm])),
                        urms=float(np.mean([r["sinc"]["urms_ss"] for r in rm])),
                        nrmse_msg=float(np.mean([r["nrmse_msg"] for r in rm])),
                        ber_msg=float(np.mean([r["integra"]["ber_total"] for r in rm])),
                        t_acq=float(np.nanmedian([r["t_acq"] for r in rm])),
                        t_acq_nan=int(np.sum([np.isnan(r["t_acq"]) for r in rm])),
                        divergiu=int(np.sum([r["divergiu"] for r in rm]))))
            out[nome].append(lin)
            a, mc = lin["artigo"], lin["mc"]
            print(f"{nome:4s} k={k:7.1f} | artigo: ST {a['st']:.3f} NRMSE {a['nrmse']:.4f} "
                  f"port {a['nrmse_port']:.4f} umax {a['umax']:9.1f} msg {a['nrmse_msg']:.3f} "
                  f"BER {a['ber']['ber_trans']:.3f}/{a['ber']['ber_reg']:.3f} '{a['ber']['texto']}' | "
                  f"MC: ST {mc['st']:.3f} ({mc['st_nao_assentou']}) port {mc['nrmse_port']:.4f} "
                  f"msg {mc['nrmse_msg']:.3f} BER {mc['ber_msg']:.4f} Tacq {mc['t_acq']:.2f}({mc['t_acq_nan']}) urms {mc['urms']:.1f} div {mc['divergiu']}")
    out["sjr_ref"] = [ce.SJR_REF_D, ce.SJR_REF_C]
    with open(os.path.join(ce.DADOS, "ganho.json"), "w") as fo:
        json.dump(out, fo, indent=1, default=float)


if __name__ == "__main__":
    main()
