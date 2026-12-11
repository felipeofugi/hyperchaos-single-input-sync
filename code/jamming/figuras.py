"""Gera as figuras da aplicação de jamming a partir de data/jamming/*.json|npz.

Saída: figures/*.pdf|png, em inglês (Figs. 9-12 do artigo). Com FIG_LANG=pt,
gera a versão em português em figures/pt/. A figura de sensibilidade ao ganho
(fig_ganho) não está no artigo e só é gerada com FIG_EXTRA=1.
Estilo comum (texto LaTeX em Times, eixos fechados, paleta Okabe-Ito):
../estilo_figuras.py. Identidade dos esquemas: cor + estilo de linha + marcador.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, ".."))
import estilo_figuras as ef
ef.aplica()

DADOS = os.path.join(AQUI, "..", "..", "data", "jamming")
FIGS = os.path.join(AQUI, "..", "..", "figures")
LANG = os.environ.get("FIG_LANG", "en")
if LANG != "en":
    FIGS = os.path.join(FIGS, LANG)
os.makedirs(FIGS, exist_ok=True)

# Rótulos: chave em português -> inglês (FIG_LANG=en). Com usetex, "%" precisa de escape.
_EN = {
    "Proposto": "Proposed",
    "Gularte et al. (2026)": "Benchmark",
    "gaussiano (barragem)": "Gaussian (barrage)",
    "tom (10 Hz)": "tone (10 Hz)",
    r"pulsado (25\%)": r"pulsed (25\%)",
    "canal de sincronização": "synchronization channel",
    "canal portador": "carrier channel",
    "ambos os canais": "both channels",
    "alvo: ": "target: ",
    "escravo": "slave",
    "mestre recebido (com jamming)": "received master (jammed)",
    "tempo na mensagem (s)": "time within the message (s)",
    "início da mensagem": "message start",
    "tempo (s)": "time (s)",
    r"mensagem $m/|m|$": r"message $m/|m|$",
    r"$\hat m/|m|$ (média no bit)": r"$\hat m/|m|$ (bit average)",
    "nível normalizado": "normalized level",
    "decodificado: “%s” (BER = %.3f)": "decoded: “%s” (BER = %.3f)",
    ", sem perturbações": ", no disturbances",
    "BER (mensagem)": "BER (message)",
    "tempo de aquisição (s), mediana": "acquisition time (s), median",
    r"ganho ($\kappa_1$ ou $k$)": r"gain ($\kappa_1$ or $k$)",
    "portadora, ": "carrier, ",
    "mensagem": "message",
    "frequência (Hz)": "frequency (Hz)",
    "DEP normalizada": "normalized PSD",
    r"corte do passa-altas $f_c$ (Hz)": r"high-pass cutoff $f_c$ (Hz)",
    "BER do atacante": "attacker BER",
    "parâmetro do receptor descasado": "mismatched receiver parameter",
    "BER do receptor": "receiver BER",
    "BER = 0,1": "BER = 0.1",
}


def L(txt):
    """Rótulo no idioma escolhido (FIG_LANG=en gera a versão em inglês)."""
    return _EN.get(txt, txt) if LANG == "en" else txt


S = ef.SERIES
EST = {"prop": dict(color=ef.AZUL, ls="-", marker="o", label=L("Proposto")),
       "gul": dict(color=ef.VERMELHAO, ls="--", marker="s", label=L("Gularte et al. (2026)"))}
TIT = {"prop": L("Proposto"), "gul": L("Gularte et al. (2026)")}
NOME_TIPO = {"gauss": L("gaussiano (barragem)"), "tom": L("tom (10 Hz)"), "pulsado": L(r"pulsado (25\%)")}
NOME_ALVO = {"sinc": L("canal de sincronização"), "port": L("canal portador"), "ambos": L("ambos os canais")}
LETRAS = "abcdefghi"


def save(fig, nome):
    fig.savefig(os.path.join(FIGS, nome + ".pdf"))
    fig.savefig(os.path.join(FIGS, nome + ".png"), dpi=220)
    plt.close(fig)


def carrega(nome):
    with open(os.path.join(DADOS, nome)) as f:
        return json.load(f)


# --------------------------------------------------------------------------
def fig_cenario():
    """Cenário B com o jamming de referência (Fig. 8 do artigo)."""
    C = carrega("cenario.json")
    Z = np.load(os.path.join(DADOS, "cenario_series.npz"))
    fig, ax = plt.subplots(3, 2, figsize=(ef.W2, 5.6))
    t_pre = 4.0
    for j, nome in enumerate(["prop", "gul"]):
        e = EST[nome]
        t = Z[f"{nome}_B_t"]
        # (a, b) canal de sincronização: mestre recebido (com jamming) e escravo
        w = (t >= t_pre + 1.0) & (t <= t_pre + 1.25)
        a = ax[0, j]
        yd = Z[f"{nome}_B_yd"][w]; xr = Z[f"{nome}_B_xd"][w] + Z[f"{nome}_B_jd"][w]
        a.plot(t[w] - t_pre, yd, color=e["color"], ls=e["ls"], lw=1.3, label=L("escravo"))
        a.plot(t[w] - t_pre, xr, color="black", lw=0.45, label=L("mestre recebido (com jamming)"), zorder=3)
        lo, hi = min(yd.min(), xr.min()), max(yd.max(), xr.max()); rg = hi - lo
        a.set_ylim(lo - 0.06 * rg, hi + 0.45 * rg)            # margem para a legenda
        a.set_xlim(1.0, 1.25)
        a.set_title(TIT[nome])
        a.set_xlabel(L("tempo na mensagem (s)"))
        a.set_ylabel(r"$x_2,\ y_2$" if nome == "prop" else r"$x_1,\ y_1$")
        a.legend(loc="upper center", ncol=2)
        # (c, d) erro da portadora normalizado pela amplitude da mensagem
        a = ax[1, j]
        a.semilogy(t, np.abs(Z[f"{nome}_B_ec"]) + 1e-6, color=e["color"], lw=0.45, rasterized=True)
        a.axhline(1.0, color="black", lw=0.7, ls=":")
        a.axvline(t_pre, color=ef.CINZA, lw=0.7, ls="--")
        a.text(t_pre + 0.06, 4e2, L("início da mensagem"), fontsize=7, va="top")
        a.text(5.94, 1.45, r"$|m|$", fontsize=7, ha="right", va="bottom")
        ta = C[nome]["B"]["t_acq"]
        a.axvline(ta, color=e["color"], lw=0.8, ls="-.")
        a.text(ta + 0.08, 4e1, r"$T_{\mathrm{acq}}=%.2f$~s" % ta, fontsize=7, va="center")
        a.set_ylim(1e-3, 1e3); a.set_xlim(0, 6)
        a.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
        a.set_xlabel(L("tempo (s)"))
        a.set_ylabel(r"$|y_c-x_c|/|m|$")
        # (e, f) mensagem e média por bit da mensagem recuperada
        a = ax[2, j]
        bm = Z[f"{nome}_B_bitmedia"]; bits = Z[f"{nome}_B_bits"]
        nb = len(bits); Tb = 2.0 / nb
        tb = (np.arange(nb) + 0.5) * Tb
        a.step(np.arange(nb + 1) * Tb, np.r_[2 * bits - 1, 2 * bits[-1] - 1], where="post",
               color=ef.CINZA, lw=0.7, label=L(r"mensagem $m/|m|$"))
        a.plot(tb, bm, ls="none", marker=e["marker"], ms=2.4, mew=0, color=e["color"],
               label=L(r"$\hat m/|m|$ (média no bit)"))
        a.axhline(0, color="black", lw=0.4)
        a.set_ylim(-2.6, 3.6); a.set_xlim(0, 2)
        a.set_xlabel(L("tempo na mensagem (s)"))
        a.set_ylabel(L("nível normalizado"))
        txt = C[nome]["B"]["integra"]["texto"]
        a.set_title(L("decodificado: “%s” (BER = %.3f)") % (txt, C[nome]["B"]["integra"]["ber_total"]))
        a.legend(loc="upper center", ncol=2)
    for k, a in enumerate(ax.flat):
        ef.painel(a, LETRAS[k])
    fig.align_ylabels(ax[:, 0]); fig.align_ylabels(ax[:, 1])
    fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=1.2)
    save(fig, "cenario_referencia")


# --------------------------------------------------------------------------
def _ber_plot(a, R, nome, tipo, alvo, pert=1.0, piso=3e-4):
    g = sorted([r for r in R if r["nome"] == nome and r["tipo"] == tipo and r["alvo"] == alvo
                and r["perturb"] == pert], key=lambda r: -r["sjr"])
    x = np.array([r["sjr"] for r in g]); y = np.array([r["ber"] for r in g])
    lo = np.array([r["ber_ic"][0] for r in g]); hi = np.array([r["ber_ic"][1] for r in g])
    e = EST[nome]
    yp = np.maximum(y, piso)
    a.fill_between(x, np.maximum(lo, piso), np.maximum(hi, piso), color=e["color"], alpha=0.15, lw=0)
    a.plot(x, yp, color=e["color"], ls=e["ls"], marker=e["marker"], ms=3, lw=1.0, label=e["label"])
    zero = y == 0
    a.plot(x[zero], yp[zero], ls="none", marker=e["marker"], ms=3, mfc="white", mec=e["color"], mew=0.8)


def fig_ber_sjr():
    """BER em função da SJR (Fig. 9 do artigo)."""
    D = carrega("sjr.json"); R = D["resumo"]
    fig, ax = plt.subplots(3, 3, figsize=(ef.W2, 5.4), sharex=True, sharey=True)
    for i, tipo in enumerate(D["tipos"]):
        for j, alvo in enumerate(D["alvos"]):
            a = ax[i, j]
            for nome in ["prop", "gul"]:
                _ber_plot(a, R, nome, tipo, alvo)
            a.set_yscale("log"); a.set_ylim(2.5e-4, 0.8)
            a.axhline(0.5, color=ef.CINZA, lw=0.5, ls=":")
            if i == 0:
                a.set_title(L("alvo: ") + NOME_ALVO[alvo])
            if j == 0:
                a.set_ylabel("BER")
            if j == 2:
                a.text(1.04, 0.5, NOME_TIPO[tipo], transform=a.transAxes, rotation=270,
                       ha="left", va="center", fontsize=8)
            if i == 2:
                a.set_xlabel("SJR (dB)")
            ef.painel(a, LETRAS[3 * i + j])
    ax[0, 0].set_xlim(42, -12)                      # SJR decrescente (mais jamming à direita)
    ax[0, 0].xaxis.set_major_locator(mticker.MultipleLocator(10))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.tight_layout(pad=0.2, h_pad=0.5, w_pad=0.6, rect=(0, 0.035, 1, 1))
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save(fig, "ber_sjr")


def fig_mitigacao():
    """Erro da portadora com jamming só no canal de sincronização (Fig. 10 do artigo)."""
    D = carrega("sjr.json"); R = D["resumo"]
    fig, ax = plt.subplots(1, 3, figsize=(ef.W2, 2.15), sharey=True)
    for j, tipo in enumerate(D["tipos"]):
        a = ax[j]
        for nome in ["prop", "gul"]:
            for pert in (1.0, 0.0):
                g = sorted([r for r in R if r["nome"] == nome and r["tipo"] == tipo and r["alvo"] == "sinc"
                            and r["perturb"] == pert], key=lambda r: -r["sjr"])
                if not g:
                    continue
                x = [r["sjr"] for r in g]; y = [r["nrmse_port"] for r in g]
                e = EST[nome]
                if pert == 1.0:
                    a.semilogy(x, y, color=e["color"], ls=e["ls"], marker=e["marker"], ms=3, lw=1.0, label=e["label"])
                else:
                    a.semilogy(x, y, color=e["color"], ls=":", marker=e["marker"], ms=3, lw=0.9, mfc="white",
                               label=TIT[nome] + L(", sem perturbações"))
        a.set_title(NOME_TIPO[tipo])
        a.set_xlabel("SJR (dB)")
        a.set_xlim(42, -12); a.xaxis.set_major_locator(mticker.MultipleLocator(10))
        ef.painel(a, LETRAS[j])
    ax[0].set_ylabel(r"$\mathrm{RMS}(y_c-x_c)/\mathrm{std}(x_c)$")
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    save(fig, "mitigacao_sinc")


def fig_ganho():
    """Sensibilidade ao ganho na aplicação (usada só na nota técnica)."""
    G = carrega("ganho.json")
    fig, ax = plt.subplots(1, 3, figsize=(ef.W2, 2.15))
    for nome in ["prop", "gul"]:
        Lg = G[nome]; e = EST[nome]
        k = np.array([l["k"] for l in Lg])
        port = np.array([l["mc"]["nrmse_port"] for l in Lg])
        ber = np.array([l["mc"]["ber_msg"] for l in Lg])
        tacq = np.array([l["mc"]["t_acq"] for l in Lg])
        kw = dict(color=e["color"], ls=e["ls"], marker=e["marker"], ms=3, lw=1.0, label=e["label"])
        ax[0].loglog(k, port, **kw)
        ax[1].loglog(k, np.maximum(ber, 3e-4), **kw)
        ax[2].loglog(k, tacq, **kw)
        ks = 500.0 if nome == "prop" else 100.0
        for a, v in zip(ax, (port, np.maximum(ber, 3e-4), tacq)):
            i = int(np.argmin(np.abs(k - ks)))
            a.plot(k[i], v[i], marker="o", ms=7, mfc="none", mec="black", mew=0.7, ls="none")
    ax[0].set_ylabel(r"$\mathrm{RMS}(y_c-x_c)/\mathrm{std}(x_c)$")
    ax[1].set_ylabel(L("BER (mensagem)"))
    ax[2].set_ylabel(L("tempo de aquisição (s), mediana"))
    for k_, a in enumerate(ax):
        a.set_xlabel(L(r"ganho ($\kappa_1$ ou $k$)"))
        ef.painel(a, LETRAS[k_])
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    save(fig, "ganho")


def fig_seguranca():
    """Espectros, ataque passa-altas e sensibilidade de chave (Fig. 11 do artigo)."""
    Sg = carrega("seguranca.json")
    fig = plt.figure(figsize=(ef.W2, 4.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
    ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    # (a) espectros normalizados
    a = ax[0]
    for nome in ["prop", "gul"]:
        E = Sg["espectros"][nome]; e = EST[nome]
        f = np.array(E["f"]); Pc = np.array(E["portadora"])
        a.loglog(f, Pc / Pc.max(), color=e["color"], ls=e["ls"], lw=1.0, label=L("portadora, ") + TIT[nome])
    E = Sg["espectros"]["prop"]
    Pm = np.array(E["mensagem"])
    a.loglog(E["f"], Pm / np.array(E["portadora"]).max(), color="black", lw=0.7, label=L("mensagem"))
    a.set_xlim(1, 300); a.set_ylim(1e-9, 3)
    a.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=6))
    a.set_xlabel(L("frequência (Hz)")); a.set_ylabel(L("DEP normalizada"))
    a.legend(loc="lower left")
    # (b) ataque passa-altas
    a = ax[1]
    for nome in ["prop", "gul"]:
        e = EST[nome]
        a.plot(Sg["fcs"], Sg[nome]["hp"], color=e["color"], ls=e["ls"], marker=e["marker"], ms=3, lw=1.0,
               label=TIT[nome])
    a.axhline(0.5, color=ef.CINZA, lw=0.5, ls=":")
    a.set_xscale("log"); a.set_ylim(0, 0.6); a.set_xlim(1.6, 100)
    a.set_xticks([2, 5, 10, 20, 40, 80]); a.set_xticklabels(["2", "5", "10", "20", "40", "80"])
    a.xaxis.set_minor_formatter(mticker.NullFormatter())
    a.set_xlabel(L(r"corte do passa-altas $f_c$ (Hz)")); a.set_ylabel(L("BER do atacante"))
    a.legend(loc="lower left")
    # (c) sensibilidade de chave: BER do receptor com um parâmetro descasado
    a = ax[2]
    d = Sg["deltas"]; i3 = d.index(0.03); i10 = d.index(0.1)
    TEX = {"a": "a", "b": "b", "c": "c", "d": "d", "h": "h", "m": "m", "n": "n", "k": "k", "r": "r",
           "beta": r"\beta", "eps": r"\epsilon", "f": "f", "g": "g"}
    x0 = 0.0; ticks = []; labs = []; w = 0.36
    for nome in ["prop", "gul"]:
        e = EST[nome]
        for q, (pn, v) in enumerate(Sg[nome]["chave"].items()):
            xx = x0 + q
            a.bar(xx - w / 2, v[i3], w, color=e["color"], lw=0,
                  label=(r"$\delta=3\%%$, %s" % TIT[nome]) if q == 0 else None)
            a.bar(xx + w / 2, v[i10], w, color="white", edgecolor=e["color"], hatch="//////", lw=0.6,
                  label=(r"$\delta=10\%%$, %s" % TIT[nome]) if q == 0 else None)
            ticks.append(xx); labs.append("$%s$" % TEX[pn])
        a.text(x0 + (len(Sg[nome]["chave"]) - 1) / 2, 0.615, TIT[nome], ha="center", va="top", fontsize=8)
        x0 += len(Sg[nome]["chave"]) + 1.2
    a.axhline(0.1, color=ef.CINZA, lw=0.6, ls=":")
    a.text(-1.9, 0.107, L("BER = 0,1"), fontsize=7, ha="left", va="bottom")
    a.set_xticks(ticks); a.set_xticklabels(labs)
    ef.sem_menores_x(a); a.tick_params(axis="x", which="major", top=False)
    a.set_ylim(0, 0.65); a.set_xlim(-2.0, x0 - 0.6)
    a.set_xlabel(L("parâmetro do receptor descasado"))
    a.set_ylabel(L("BER do receptor"))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4)
    for k_, a in enumerate(ax):
        ef.painel(a, LETRAS[k_])
    fig.tight_layout(pad=0.2, h_pad=0.8, w_pad=1.2)
    save(fig, "seguranca")


if __name__ == "__main__":
    figs = [fig_cenario, fig_ber_sjr, fig_mitigacao, fig_seguranca]
    if os.environ.get("FIG_EXTRA") == "1":
        figs.append(fig_ganho)
    for f in figs:
        try:
            f(); print("ok", f.__name__)
        except FileNotFoundError as ex:
            print("faltam dados para", f.__name__, ":", ex)
