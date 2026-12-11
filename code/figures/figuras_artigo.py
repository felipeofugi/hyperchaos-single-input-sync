"""Figures of Sections II and V (proposed system) for the IEEE Access paper.

Reads data/system/* and data/sync/*; writes figures/*.pdf|png (Figs. 1-7 of the paper).
Common style (LaTeX/Times text, boxed axes, Okabe-Ito colours): ../estilo_figuras.py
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

DA = os.path.join(AQUI, "..", "..", "data", "system")     # Section II data
D = os.path.join(AQUI, "..", "..", "data", "sync")        # Sections IV-V data
FIG = os.path.join(AQUI, "..", "..", "figures")
os.makedirs(FIG, exist_ok=True)
S, LS = ef.SERIES, ef.LS


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
def attractor():
    """Fig. 1: three-dimensional projections of the attractor (double column)."""
    T = np.loadtxt(os.path.join(DA, "traj.txt"))
    T = T[T[:, 0] <= T[0, 0] + 15.0]          # 15 time units: visible strands
    t, x1, x2, x3, x4 = T.T
    triples = [((x1, x2, x3), ("$x_1$", "$x_2$", "$x_3$")),
               ((x1, x2, x4), ("$x_1$", "$x_2$", "$x_4$")),
               ((x2, x3, x4), ("$x_2$", "$x_3$", "$x_4$")),
               ((x1, x3, x4), ("$x_1$", "$x_3$", "$x_4$"))]
    fig = plt.figure(figsize=(ef.W2, 1.9))
    for i, ((u, v, w), (lu, lv, lw_)) in enumerate(triples):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        ax.set_facecolor("none")                   # do not hide the neighbour's z label
        ax.plot(u, v, w, color=ef.AZUL, lw=0.15, alpha=0.8, rasterized=True)
        ax.view_init(elev=24, azim=-58)
        ax.set_box_aspect(None, zoom=0.82)
        ax.set_xlabel(lu, labelpad=-7); ax.set_ylabel(lv, labelpad=-7)
        ax.zaxis.set_rotate_label(False)
        ax.set_zlabel(lw_, labelpad=-6)
        ax.tick_params(axis="both", which="major", labelsize=6, pad=-2.5)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(mticker.MaxNLocator(4))
            axis.pane.fill = False
            axis.pane.set_edgecolor(ef.CINZA)
            axis.pane.set_linewidth(0.4)
            axis._axinfo["grid"]["color"] = ef.CINZA_CLARO
            axis._axinfo["grid"]["linewidth"] = 0.4
            axis._axinfo["tick"]["inward_factor"] = 0.0
            axis._axinfo["tick"]["outward_factor"] = 0.3
        ax.text2D(0.02, 0.95, "(%s)" % "abcd"[i], transform=ax.transAxes, fontsize=8)
    fig.subplots_adjust(left=0.0, right=0.985, bottom=0.0, top=1.0, wspace=0.02)
    save(fig, "attractor3d")


def lyapunov():
    L = json.load(open(os.path.join(DA, "lyap_longo.json")))
    H = np.array(L["hist"])
    fig, ax = plt.subplots(figsize=(ef.W1, 2.05))
    lab = [r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$", r"$\lambda_4$"]
    for i in range(4):
        ax.plot(H[:, 0], H[:, i + 1], color=S[i], ls=LS[i], lw=1.1, label=lab[i])
        ax.annotate("$%.3f$" % L["media"][i], xy=(H[-1, 0], H[-1, i + 1]),
                    xytext=(-2, 3.5 if i != 2 else -8.5), textcoords="offset points", ha="right", fontsize=7)
    ax.set_xscale("log"); ax.set_xlim(H[0, 0], H[-1, 0])
    ax.set_xlabel(r"averaging time $T$"); ax.set_ylabel("Lyapunov exponents")
    ax.set_ylim(-17.5, 4.5)
    ax.legend(ncol=4, loc="center", bbox_to_anchor=(0.5, 0.57))
    fig.tight_layout(pad=0.2)
    save(fig, "lyapunov")


def bifurcation():
    B = np.loadtxt(os.path.join(DA, "bif_r.txt")); Lr = np.loadtxt(os.path.join(DA, "ly_r.txt"))
    fig, ax = plt.subplots(2, 1, figsize=(ef.W1, 3.25), sharex=True)
    for a in ax:
        a.axvspan(19.1, 29.9, color=ef.CINZA_CLARO, lw=0, zorder=0)
        a.axvline(22, color=ef.CINZA, lw=0.6, ls="--", zorder=1)
    ax[0].scatter(B[:, 0], B[:, 1], s=0.15, color="black", lw=0, alpha=0.5, rasterized=True, zorder=2)
    ax[0].set_ylabel(r"local maxima of $x_2$")
    ax[0].text(22.4, 28.2, r"nominal $r=22$", fontsize=7, va="top")
    lab = [r"$\lambda_1$", r"$\lambda_2$", r"$\lambda_3$"]
    for i in range(3):
        ax[1].plot(Lr[:, 0], Lr[:, i + 1], color=S[i], ls=LS[i], lw=1.0, label=lab[i], zorder=3)
    ax[1].axhline(0, color="black", lw=0.5, zorder=2)
    ax[1].set_ylim(-2.6, 5.8); ax[1].set_xlim(5, 35)
    ax[1].set_xlabel("$r$"); ax[1].set_ylabel("Lyapunov exponents")
    ax[1].text(24.5, 5.45, r"hyperchaos ($\lambda_1,\lambda_2>0$)", ha="center", va="top", fontsize=7)
    ax[1].legend(ncol=3, loc="lower right")
    ef.painel(ax[0], "a"); ef.painel(ax[1], "b")
    fig.align_ylabels(ax)
    fig.tight_layout(pad=0.2, h_pad=0.3)
    save(fig, "bifurcation")


def sync_theorem():
    th = json.load(open(os.path.join(D, "theory3.json")))
    eps = th["eta=0.01"]["eps"]
    A = np.loadtxt(os.path.join(D, "simA_uniforme.txt"))
    fig, ax = plt.subplots(2, 2, figsize=(ef.W1, 2.8), sharex=True)
    for i, a in enumerate(ax.flat):
        a.semilogy(A[:, 0], np.abs(A[:, i + 1]) + 1e-12, color=S[i], lw=0.45, rasterized=True)
        a.axhline(eps[i], color="black", lw=0.8, ls="--")
        a.text(0.97, 0.955, r"$\varepsilon_%d=%s$" % (i + 1, ("%.3g" % eps[i])), transform=a.transAxes,
               ha="right", va="top", fontsize=7)
        a.axvline(1.0, color=ef.CINZA, lw=0.6, ls=":")
        a.set_ylim(1e-5, 1e3); a.set_xlim(0, A[-1, 0])
        a.set_ylabel(r"$|e_%d|$" % (i + 1))
        a.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=5))
        if i >= 2:
            a.set_xlabel("$t$")
    fig.align_ylabels(ax[:, 0])
    fig.tight_layout(pad=0.2, w_pad=0.6, h_pad=0.3)
    save(fig, "sync_theorem")


def sync_states():
    """Master x_i and slave y_i = x_i + e_i, i = 1..4, around the activation of the control."""
    C = np.loadtxt(os.path.join(D, "simC_eta0.01.txt"))
    t = C[:, 0]
    m = (t >= 0.5) & (t <= 2.5)
    fig, ax = plt.subplots(2, 2, figsize=(ef.W2, 3.3), sharex=True)
    for i, a in enumerate(ax.flat):
        x = C[m, 6 + i]; y = x + C[m, i + 1]
        a.plot(t[m], x, color=S[0], lw=0.9, label=r"master $x_%d$" % (i + 1))
        a.plot(t[m], y, color=S[1], lw=0.9, ls="--", label=r"slave $y_%d$" % (i + 1))
        a.axvline(1.0, color=ef.CINZA, lw=0.6, ls=":")
        a.set_xlim(0.5, 2.5)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max()); pad = 0.08 * (hi - lo)
        a.set_ylim(lo - pad, hi + 0.35 * (hi - lo))      # headroom for the legend
        a.set_ylabel(r"$x_%d,\ y_%d$" % (i + 1, i + 1))
        a.legend(ncol=2, loc="upper right")
        if i >= 2:
            a.set_xlabel("$t$")
        ef.painel(a, "abcd"[i])
    fig.align_ylabels(ax[:, 0]); fig.align_ylabels(ax[:, 1])
    fig.tight_layout(pad=0.2, w_pad=1.0, h_pad=0.4)
    save(fig, "sync_states")


def sync_practical():
    C = np.loadtxt(os.path.join(D, "simC_eta0.01.txt"))
    t = C[:, 0]
    fig, ax = plt.subplots(2, 1, figsize=(ef.W1, 2.7))
    m = t <= 6
    for i in range(4):
        ax[0].plot(t[m], C[m, i + 1], color=S[i], ls=LS[i], lw=0.8, label="$e_%d$" % (i + 1))
    ax[0].axvline(1.0, color=ef.CINZA, lw=0.6, ls=":")
    ax[0].set_xlim(0, 6); ax[0].set_ylim(-32, 48)
    ax[0].set_ylabel("errors"); ax[0].set_xlabel("$t$")
    ax[0].legend(ncol=4, loc="upper right")
    mm = (t >= 20) & (t <= 30)
    for i in range(4):
        ax[1].plot(t[mm], C[mm, i + 1], color=S[i], ls=LS[i], lw=0.6)
    ax[1].set_xlim(20, 30)
    ax[1].set_ylabel("errors"); ax[1].set_xlabel("$t$")
    for a, l in zip(ax, "ab"):
        ef.painel(a, l)
    fig.align_ylabels(ax)
    fig.tight_layout(pad=0.2, h_pad=0.4)
    save(fig, "sync_practical")


def gain_sweep():
    G = [l.split() for l in open(os.path.join(D, "gain_sweep.txt"))]
    K = np.array([float(g[0].split("=")[1]) for g in G])
    rms = np.array([[float(g[j]) for j in range(7, 11)] for g in G])
    urms = np.array([float(g[14]) for g in G])
    cle = np.loadtxt(os.path.join(D, "cle.txt"))
    fig, ax = plt.subplots(1, 3, figsize=(ef.W2, 2.05))
    for i in range(4):
        ax[0].loglog(K, rms[:, i], color=S[i], ls=LS[i], marker=ef.MK[i], ms=2.6, lw=0.9,
                     label="$e_%d$" % (i + 1))
    ax[0].set_xlabel(r"$\kappa_1$"); ax[0].set_ylabel(r"RMS error ($t>20$)")
    ax[0].legend(ncol=2, loc="upper right")
    ax[1].semilogx(cle[1:, 0], cle[1:, 1], "o-", color=S[0], ms=2.6, lw=0.9)
    ax[1].axhline(0, color="black", lw=0.5)
    ax[1].set_xlabel(r"$\kappa_1$"); ax[1].set_ylabel("largest conditional exponent")
    ax[2].loglog(K, urms, "o-", color="black", ms=2.6, lw=0.9)
    ax[2].set_xlabel(r"$\kappa_1$"); ax[2].set_ylabel(r"RMS of $u$ ($t>20$)")
    for a in (ax[0], ax[2]):
        a.axvspan(10, 45, color=ef.CINZA_CLARO, lw=0, zorder=0); a.set_xlim(10, 2e4)
    for a in ax:
        a.axvline(500, color="black", lw=0.7, ls="--")
    ax[2].text(560, 0.75, r"$\kappa_1=500$", transform=ax[2].get_xaxis_transform(), fontsize=7)
    for a, l in zip(ax, "abc"):
        ef.painel(a, l)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    save(fig, "gain_sweep")


if __name__ == "__main__":
    for f in (attractor, lyapunov, bifurcation, sync_theorem, sync_states, sync_practical, gain_sweep):
        try:
            f(); print("ok", f.__name__)
        except FileNotFoundError as ex:
            print("missing data for", f.__name__, ex)
