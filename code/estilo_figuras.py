"""Estilo comum das figuras do artigo (IEEE Access) e da nota técnica.

* Texto e matemática renderizados pelo LaTeX com Times (pacote newtx), a mesma
  família tipográfica do corpo do artigo.
* Tamanhos finais: coluna simples 3,5 in e coluna dupla 7,16 in; fontes de
  8 pt (rótulos) e 7 pt (marcas e legendas) já no tamanho de impressão.
* Eixos fechados, marcas para dentro nos quatro lados e marcas menores.
* Paleta Okabe-Ito (segura para daltonismo), sempre combinada com estilo de
  linha ou marcador, para que a identidade das séries não dependa só da cor.

Requer uma instalação LaTeX com newtx, dvipng e ghostscript.
"""
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler

W1, W2 = 3.5, 7.16                      # larguras de coluna da IEEE (in)

AZUL, VERMELHAO, VERDE, ROXO = "#0072B2", "#D55E00", "#009E73", "#CC79A7"
LARANJA, CEU = "#E69F00", "#56B4E9"
SERIES = [AZUL, VERMELHAO, VERDE, ROXO]
LS = ["-", "--", "-.", ":"]
MK = ["o", "s", "^", "D"]
CINZA = "0.40"                          # elementos de referência
CINZA_CLARO = "0.88"                    # faixas sombreadas, painéis 3D


def aplica():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext}"
                               r"\usepackage{newtxmath}\usepackage{amsmath}",
        "font.family": "serif",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "axes.edgecolor": "black", "axes.labelcolor": "black",
        "axes.titlepad": 3, "axes.labelpad": 2,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "lines.linewidth": 1.0, "lines.markersize": 3.0,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.3, "legend.columnspacing": 1.2, "legend.labelspacing": 0.3,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "hatch.linewidth": 0.6,
    })


def painel(ax, letra, **kw):
    """Rótulo de painel, (a), (b), ..., alinhado à esquerda acima do eixo
    (fora da área de dados, para nunca encobrir curvas)."""
    kw.setdefault("fontsize", 8)
    kw.setdefault("pad", 2.5)
    return ax.set_title("(%s)" % letra, loc="left", **kw)


def sem_menores_x(ax):
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", which="minor", top=False, bottom=False)
