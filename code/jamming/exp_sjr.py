"""Robustez ao jamming: BER e erro da portadora em função da SJR.

Grade: 2 esquemas x 3 tipos de jamming (gaussiano de barragem, tom em 10 Hz,
pulsado) x 3 alvos (canal de sincronização, canal portador, ambos) x 9 SJRs,
com NMC realizações de Monte Carlo (CI aleatória com o mestre no atrator e
jamming independente). O jamming atua durante toda a simulação, inclusive no
preâmbulo de 4 s; a mensagem ocupa [4, 6] s. Perturbações nominais de cada
esquema. Uma série adicional repete o caso "sincronização, gaussiano" sem
perturbações, para isolar o efeito do jamming.

Saída: data/jamming/sjr.json
"""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cenario as ce

SJRS = [40, 30, 20, 15, 10, 5, 0, -5, -10]
TIPOS = ["gauss", "tom", "pulsado"]
ALVOS = ["sinc", "port", "ambos"]
NMC = 12
T_PRE = 4.0


def _um(arg):
    nome, tipo, alvo, sjr, seed, perturb = arg
    sd = sjr if alvo in ("sinc", "ambos") else np.inf
    sc = sjr if alvo in ("port", "ambos") else np.inf
    r = ce.transmite(nome, T_PRE, tipo, sd, sc, seed, "aleatoria", perturb=perturb)
    c = ce.SIS[nome]["carrier"]
    return dict(nome=nome, tipo=tipo, alvo=alvo, sjr=sjr, seed=seed, perturb=perturb,
                ber=r["integra"]["ber_total"], ber_amostra=r["amostra"]["ber_total"],
                nrmse_msg=r["nrmse_msg"], nrmse_port=r["sinc"]["nrmse"][c],
                nrmse_medio=r["sinc"]["nrmse_medio"], urms=r["sinc"]["urms_ss"],
                t_acq=r["t_acq"], divergiu=r["divergiu"])


def main():
    tarefas = []
    for nome in ce.SIS:
        for tipo in TIPOS:
            for alvo in ALVOS:
                for sjr in SJRS:
                    for j in range(NMC):
                        tarefas.append((nome, tipo, alvo, sjr, 1000 + j, 1.0))
        for sjr in SJRS:
            for j in range(NMC):
                tarefas.append((nome, "gauss", "sinc", sjr, 1000 + j, 0.0))
    t0 = time.time()
    with Pool() as pool:
        linhas = pool.map(_um, tarefas, chunksize=4)
    print("%d simulações em %.0f s" % (len(linhas), time.time() - t0))
    # resumo
    resumo = []
    chaves = sorted({(l["nome"], l["tipo"], l["alvo"], l["perturb"]) for l in linhas})
    for (nome, tipo, alvo, pert) in chaves:
        for sjr in SJRS:
            g = [l for l in linhas if (l["nome"], l["tipo"], l["alvo"], l["perturb"], l["sjr"]) == (nome, tipo, alvo, pert, sjr)]
            b = np.array([l["ber"] for l in g])
            nbits = 133 * len(g)
            nerr = int(round(b.sum() * 133))
            # intervalo de Wilson (95%) para a BER agregada
            p = nerr / nbits; z = 1.96
            den = 1 + z * z / nbits
            cen = (p + z * z / (2 * nbits)) / den
            meia = z * np.sqrt(p * (1 - p) / nbits + z * z / (4 * nbits * nbits)) / den
            resumo.append(dict(nome=nome, tipo=tipo, alvo=alvo, perturb=pert, sjr=sjr,
                               ber=p, ber_ic=[max(0.0, cen - meia), cen + meia],
                               ber_amostra=float(np.mean([l["ber_amostra"] for l in g])),
                               nrmse_port=float(np.median([l["nrmse_port"] for l in g])),
                               nrmse_port_q=[float(np.percentile([l["nrmse_port"] for l in g], 25)),
                                             float(np.percentile([l["nrmse_port"] for l in g], 75))],
                               nrmse_msg=float(np.median([l["nrmse_msg"] for l in g])),
                               urms=float(np.median([l["urms"] for l in g])),
                               t_acq=float(np.nanmedian([l["t_acq"] for l in g])) if not all(np.isnan([l["t_acq"] for l in g])) else float("nan"),
                               divergiu=int(sum(l["divergiu"] for l in g))))
            r = resumo[-1]
            print(f"{nome:4s} {tipo:7s} {alvo:5s} pert={pert:.0f} SJR {sjr:4d}: BER {r['ber']:.4f} "
                  f"[{r['ber_ic'][0]:.4f},{r['ber_ic'][1]:.4f}] amostra {r['ber_amostra']:.3f} "
                  f"NRMSEport {r['nrmse_port']:.4f} msg {r['nrmse_msg']:.3f} Tacq {r['t_acq']:.2f} div {r['divergiu']}")
    with open(os.path.join(ce.DADOS, "sjr.json"), "w") as fo:
        json.dump(dict(sjrs=SJRS, tipos=TIPOS, alvos=ALVOS, nmc=NMC, t_pre=T_PRE,
                       resumo=resumo, execucoes=linhas), fo, indent=1, default=float)


if __name__ == "__main__":
    main()
