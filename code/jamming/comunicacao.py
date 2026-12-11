"""Mensagem, jamming, decodificação e métricas da aplicação de comunicação segura.

Tudo aqui é comum aos dois esquemas comparados (proposto e Gularte et al.),
para que a comparação use exatamente o mesmo canal, a mesma mensagem, o mesmo
decodificador e as mesmas métricas.
"""
import numpy as np
from scipy import stats, signal

# --------------------------------------------------------------------------
# Protocolo de referência (Gularte et al., Nonlinear Dyn. 114:1099, 2026)
# --------------------------------------------------------------------------
TEXTO = "Secure Transmission"   # mensagem usada no artigo de referência
NBITS_CHAR = 7                   # ASCII de 7 bits
T_TOTAL = 2.0                    # duração da transmissão (s)
DT = 0.0025 / 60.0               # passo de integração do artigo (delta = 0.0025/F, F = 60)
T_TRANS = 0.4                    # fim do transitório usado nas Tabelas 4-5 do artigo (s)
# Razão mensagem/portadora do artigo: |m| = 1 sobre x5, com std(x5) = 44.57
# (medido em escala.py). Usada para fixar a amplitude da mensagem no esquema
# proposto com a MESMA razão mensagem/portadora.
RAZAO_MSG_PORT = 1.0 / 44.57


def texto_para_bits(texto=TEXTO, nb=NBITS_CHAR):
    bits = []
    for ch in texto:
        c = ord(ch)
        bits.extend([(c >> (nb - 1 - i)) & 1 for i in range(nb)])
    return np.array(bits, dtype=np.int64)


def bits_para_texto(bits, nb=NBITS_CHAR):
    out = []
    for i in range(0, len(bits) - nb + 1, nb):
        c = 0
        for b in bits[i:i + nb]:
            c = (c << 1) | int(b)
        out.append(chr(c) if 32 <= c < 127 else "·")
    return "".join(out)


def mensagem_nrz(bits, amp, dt=DT, T=T_TOTAL):
    """Sinal NRZ +-amp (bit 1 -> +amp), um valor por passo de integração."""
    n = int(round(T / dt)) + 1
    t = np.arange(n) * dt
    Tb = T / len(bits)
    idx = np.minimum((t / Tb).astype(np.int64), len(bits) - 1)
    return amp * (2.0 * bits[idx] - 1.0), Tb


# --------------------------------------------------------------------------
# Jamming (um valor por passo, mantido durante o passo)
# --------------------------------------------------------------------------
def jamming(tipo, sigma, n, dt=DT, rng=None, f_tom=10.0, ciclo=0.25, periodo=0.06):
    """Gera jamming com potência média sigma**2.

    gauss   : barragem gaussiana branca, nova amostra a cada passo (artigo).
    tom     : senoide de frequência f_tom (Hz) e fase aleatória, amplitude sigma*sqrt(2).
    pulsado : rajadas gaussianas com ciclo de trabalho ``ciclo`` e período
              ``periodo`` (s); potência de pico sigma**2/ciclo.
    """
    rng = np.random.default_rng() if rng is None else rng
    if sigma == 0.0:
        return np.zeros(n)
    if tipo == "gauss":
        return sigma * rng.standard_normal(n)
    t = np.arange(n) * dt
    if tipo == "tom":
        return sigma * np.sqrt(2.0) * np.sin(2 * np.pi * f_tom * t + rng.uniform(0, 2 * np.pi))
    if tipo == "pulsado":
        fase = rng.uniform(0, periodo)
        on = ((t + fase) % periodo) < ciclo * periodo
        return on * (sigma / np.sqrt(ciclo)) * rng.standard_normal(n)
    raise ValueError(tipo)


def sigma_por_sjr(std_sinal, sjr_db):
    """Desvio do jamming para uma razão sinal/jamming (dB) sobre o canal."""
    return std_sinal * 10.0 ** (-sjr_db / 20.0)


# --------------------------------------------------------------------------
# Decodificação
# --------------------------------------------------------------------------
def decodifica(t, mhat, nbits, Tb, metodo="integra"):
    """Decide cada bit a partir da mensagem recuperada mhat(t).

    integra : integra-e-descarta (média de mhat no intervalo do bit) e sinal.
    amostra : sinal de mhat no centro do bit (limiar em zero, como no artigo).
    """
    k = np.minimum((t / Tb).astype(np.int64), nbits - 1)
    if metodo == "integra":
        s = np.bincount(k, weights=np.nan_to_num(mhat), minlength=nbits)
        return (s >= 0).astype(np.int64)
    centros = (np.arange(nbits) + 0.5) * Tb
    v = np.interp(centros, t, np.nan_to_num(mhat))
    return (v >= 0).astype(np.int64)


def ber(bits, bits_hat, Tb, t0=0.0, t1=None):
    """Taxa de erro de bit nos bits cujo centro cai em [t0, t1)."""
    centros = (np.arange(len(bits)) + 0.5) * Tb
    t1 = np.inf if t1 is None else t1
    sel = (centros >= t0) & (centros < t1)
    if sel.sum() == 0:
        return np.nan
    return float(np.mean(bits[sel] != bits_hat[sel]))


def tempo_decodificacao(bits, bits_hat, Tb):
    """Instante a partir do qual todos os bits seguintes estão corretos."""
    erro = np.nonzero(bits != bits_hat)[0]
    if len(erro) == 0:
        return 0.0
    if erro[-1] == len(bits) - 1:
        return np.nan
    return float((erro[-1] + 1) * Tb)


# --------------------------------------------------------------------------
# Métricas de sincronização
# --------------------------------------------------------------------------
def metricas_sinc(t, X, Y, U, std_ref, t_ss=T_TRANS, banda=0.05):
    """Métricas normalizadas pela amplitude (desvio padrão) de cada estado.

    e_i = y_i - x_i (erro verdadeiro, sem o jamming).
    NRMSE_i   : RMS(e_i)/std(x_i) em t >= t_ss
    ST_i      : primeiro instante após o qual |e_i|/std(x_i) <= banda até o fim
    Eres      : max ||e(t)/std||_2 na janela final de 0,1 s
    """
    E = (Y - X) / std_ref
    ss = t >= t_ss
    nrmse = np.sqrt(np.nanmean(E[ss] ** 2, axis=0))
    st = []
    for i in range(E.shape[1]):
        fora = np.nonzero(np.abs(E[:, i]) > banda)[0]
        if len(fora) == 0:
            st.append(0.0)
        elif fora[-1] == len(t) - 1:
            st.append(np.nan)
        else:
            st.append(float(t[fora[-1] + 1]))
    fim = t >= t[-1] - 0.1
    eres = float(np.nanmax(np.linalg.norm(E[fim], axis=1)))
    return dict(nrmse=nrmse.tolist(), nrmse_medio=float(np.mean(nrmse)),
                st=st, st_medio=float(np.mean(st)) if not np.any(np.isnan(st)) else np.nan,
                eres=eres, umax=float(np.nanmax(np.abs(U))),
                urms_ss=float(np.sqrt(np.nanmean(U[ss] ** 2))))


# --------------------------------------------------------------------------
# Confidencialidade
# --------------------------------------------------------------------------
def kendall(m, s, t, t0=T_TRANS, nmax=4000):
    sel = np.nonzero(t >= t0)[0]
    sel = sel[:: max(1, len(sel) // nmax)]
    tau, p = stats.kendalltau(m[sel], s[sel])
    return float(tau), float(p)


def entropia_padronizada(x, nmax=4000):
    """Entropia diferencial (bits) do sinal padronizado (média 0, variância 1),
    estimada por KDE. O máximo, para uma gaussiana, é 0.5*log2(2*pi*e) = 2.047."""
    x = np.asarray(x)[:: max(1, len(x) // nmax)]
    z = (x - x.mean()) / x.std()
    kde = stats.gaussian_kde(z)
    return float(-np.mean(np.log2(kde(z))))


def espectro_f90(x, dt):
    """Frequência abaixo da qual está 90% da potência (sinal sem média)."""
    x = np.asarray(x) - np.mean(x)
    P = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), dt)
    c = np.cumsum(P) / P.sum()
    return float(f[np.searchsorted(c, 0.9)])


def bisbilhoteiro_passa_altas(t, s, bits, Tb, fc, dt):
    """Ataque sem chave: filtra o sinal transmitido com um passa-altas de
    Butterworth (4a ordem, corte fc) e decide por integra-e-descarta."""
    sos = signal.butter(4, fc, btype="highpass", fs=1.0 / dt, output="sos")
    y = signal.sosfiltfilt(sos, s)
    bh = decodifica(t, y, len(bits), Tb, "integra")
    # a polaridade é desconhecida para o atacante: usa a melhor das duas
    b1 = ber(bits, bh, Tb, T_TRANS)
    return min(b1, 1.0 - b1)
