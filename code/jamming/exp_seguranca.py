"""Confidencialidade da portadora e ataques simples, nos dois esquemas.

1. Estatísticas do sinal transmitido s = x_c + m + h_c (janela da mensagem):
   correlação de Kendall com m e entropia diferencial padronizada.
2. Ataque sem chave por limiar direto: decide os bits por integra-e-descarta
   sobre s - média(s).
3. Ataque por filtragem: passa-altas de Butterworth (4a ordem, corte fc) sobre
   s seguido de integra-e-descarta, para uma faixa de fc. Explora a separação
   espectral entre a mensagem (66,5 bit/s) e a portadora caótica.
4. Sensibilidade de chave: BER do receptor legítimo quando um parâmetro do
   escravo difere do mestre por um fator relativo delta.
5. Espectros (Welch) da portadora e da mensagem, para a figura.

Saída: data/jamming/seguranca.json
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cenario as ce
import comunicacao as cm

T_PRE = 4.0
NMC = 12
FCS = [2, 5, 10, 15, 20, 30, 40, 60, 80]
DELTAS = [1e-3, 1e-2, 3e-2, 0.1, 0.3]
# todos os parâmetros de cada sistema (índice no vetor de parâmetros, nome)
PARS = {"prop": list(enumerate(["a", "b", "c", "h", "m", "n", "k", "r", "beta", "d"])),
        "gul": list(enumerate(["a", "b", "c", "d", "eps", "f", "g", "h"]))}


def _ataques(arg):
    nome, seed = arg
    r = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, seed, "aleatoria", guarda=True)
    S = r["serie"]; c = ce.SIS[nome]["carrier"]
    t = S["t"]; s = S["X"][:, c] + S["m"] + S["jc"]
    w = t >= T_PRE - 1e-12
    tw = t[w] - T_PRE; sw = s[w]; mw = S["m"][w]
    bits, Tb = S["bits"], S["Tb"]
    # ataque direto
    bh = cm.decodifica(tw, sw - sw.mean(), len(bits), Tb, "integra")
    b = cm.ber(bits, bh, Tb); direto = min(b, 1 - b)
    # ataque passa-altas (filtra a série inteira e avalia na janela)
    hp = []
    for fc in FCS:
        sos = signal.butter(4, fc, btype="highpass", fs=1.0 / cm.DT, output="sos")
        y = signal.sosfiltfilt(sos, s)[w]
        bh = cm.decodifica(tw, y, len(bits), Tb, "integra")
        b = cm.ber(bits, bh, Tb)
        hp.append(min(b, 1 - b))
    tau, p = cm.kendall(mw, sw, tw, t0=cm.T_TRANS)
    return dict(nome=nome, seed=seed, direto=direto, hp=hp, kendall=tau, kendall_p=p,
                ent_s=cm.entropia_padronizada(sw), ent_m=cm.entropia_padronizada(mw),
                ber_legitimo=r["integra"]["ber_total"])


def _chave(arg):
    nome, ip, delta, seed = arg
    ps = ce.SIS[nome]["p"].copy()
    ps[ip] *= (1.0 + delta)
    r = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, seed, "aleatoria", p_escravo=ps)
    return dict(nome=nome, ip=ip, delta=delta, seed=seed, ber=r["integra"]["ber_total"],
                nrmse_msg=r["nrmse_msg"])


def espectros():
    out = {}
    for nome in ce.SIS:
        r = ce.transmite(nome, T_PRE, "gauss", ce.SJR_REF_D, ce.SJR_REF_C, 7, "aleatoria", guarda=True)
        S = r["serie"]; c = ce.SIS[nome]["carrier"]
        w = S["t"] >= T_PRE
        nper = 2 ** 14
        f, Pc = signal.welch(S["X"][w, c] - S["X"][w, c].mean(), fs=1 / cm.DT, nperseg=nper)
        _, Pm = signal.welch(S["m"][w], fs=1 / cm.DT, nperseg=nper)
        _, Pd = signal.welch(S["X"][w, ce.SIS[nome]["drive"]] - S["X"][w, ce.SIS[nome]["drive"]].mean(),
                             fs=1 / cm.DT, nperseg=nper)
        sel = (f > 0) & (f <= 300)
        out[nome] = dict(f=f[sel].tolist(), portadora=Pc[sel].tolist(), mensagem=Pm[sel].tolist(),
                         sinc=Pd[sel].tolist())
    return out


def main():
    tarefas_a = [(n, 3000 + j) for n in ce.SIS for j in range(NMC)]
    tarefas_k = [(n, ip, d, 4000 + j) for n in ce.SIS for (ip, _) in PARS[n] for d in DELTAS for j in range(6)]
    with Pool() as pool:
        ra = pool.map(_ataques, tarefas_a)
        rk = pool.map(_chave, tarefas_k)
    res = dict(fcs=FCS, deltas=DELTAS, pars={n: [p[1] for p in PARS[n]] for n in PARS})
    for nome in ce.SIS:
        g = [x for x in ra if x["nome"] == nome]
        res[nome] = dict(
            direto=float(np.mean([x["direto"] for x in g])),
            hp=np.mean([x["hp"] for x in g], axis=0).tolist(),
            hp_min=np.min([x["hp"] for x in g], axis=0).tolist(),
            kendall=float(np.mean([x["kendall"] for x in g])),
            kendall_abs_max=float(np.max(np.abs([x["kendall"] for x in g]))),
            ent_s=float(np.mean([x["ent_s"] for x in g])),
            ent_m=float(np.mean([x["ent_m"] for x in g])),
            ber_legitimo=float(np.mean([x["ber_legitimo"] for x in g])),
            chave={})
        for (ip, pn) in PARS[nome]:
            res[nome]["chave"][pn] = [float(np.mean([x["ber"] for x in rk if x["nome"] == nome and x["ip"] == ip and x["delta"] == d]))
                                     for d in DELTAS]
        R = res[nome]
        print(f"{nome}: legítimo BER {R['ber_legitimo']:.4f} | direto {R['direto']:.3f} | Kendall {R['kendall']:.4f} "
              f"(max|tau| {R['kendall_abs_max']:.4f}) | entropia s {R['ent_s']:.3f} m {R['ent_m']:.3f} bits")
        print("   passa-altas fc", FCS, "-> BER", np.round(R["hp"], 3))
        for pn, v in R["chave"].items():
            print(f"   chave {pn:4s} delta {DELTAS} -> BER {np.round(v, 3)}")
    res["ent_gauss"] = 0.5 * np.log2(2 * np.pi * np.e)
    res["espectros"] = espectros()
    with open(os.path.join(ce.DADOS, "seguranca.json"), "w") as fo:
        json.dump(res, fo, indent=1, default=float)


if __name__ == "__main__":
    main()
