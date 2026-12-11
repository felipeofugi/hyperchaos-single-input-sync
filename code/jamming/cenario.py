"""Cenário comum de transmissão: os dois esquemas sob o mesmo canal.

Protocolo de comparação (ver README.md):
  * banda igual: F_prop é escolhido em escala.py para que o canal de
    sincronização dos dois esquemas tenha o mesmo f90 (14,1 Hz);
  * mesma mensagem ("Secure Transmission", 133 bits em 2 s) e mesma razão
    mensagem/portadora (a do artigo de referência: |m| = 1 sobre x5);
  * jamming com potência definida pela razão sinal/jamming (SJR) de cada canal;
  * mesmo passo de integração e mesma retenção do jamming (0,0025/60 s);
  * mesmo decodificador e mesmas métricas.
"""
import json, os
import numpy as np
from modelos import simulate, P_PROP, P_GUL
import comunicacao as cm

AQUI = os.path.dirname(os.path.abspath(__file__))
DADOS = os.path.join(AQUI, "..", "..", "data", "jamming")
FIGS = os.path.join(AQUI, "..", "..", "figures")
os.makedirs(DADOS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

_ESC = json.load(open(os.path.join(DADOS, "escala.json")))

# Ganhos: o de Gularte é o do artigo (k = 100). O do proposto foi escolhido em
# exp_ganho.py pelo mesmo critério empírico do artigo (compromisso entre erro
# em regime, transitório e esforço de controle).
K1_PROP, K3_PROP = 500.0, 1.0
K_GUL = 100.0

SIS = {
    "prop": dict(sid=0, p=P_PROP, F=_ESC["F_prop"], k1=K1_PROP, k3=K3_PROP,
                 cfg=np.array([1.0, 1.0, 1.0]), drive=1, carrier=0,
                 std=np.array(_ESC["prop"]["std"]), nx=4,
                 rotulo="Proposto (4D hipercaótico)"),
    "gul": dict(sid=1, p=P_GUL, F=_ESC["F_gul"], k1=K_GUL, k3=0.0,
                cfg=np.array([1.0, 0.0, 1.0]), drive=0, carrier=4,
                std=np.array(_ESC["gul"]["std"]), nx=6,
                rotulo="Gularte et al. (2026)"),
}
# amplitude da mensagem: mesma razão mensagem/portadora do artigo (|m|=1 em x5)
_RAZAO = 1.0 / SIS["gul"]["std"][4]
for _s in SIS.values():
    _s["amp"] = 1.0 if _s["sid"] == 1 else _RAZAO * _s["std"][_s["carrier"]]

# Nível de jamming do artigo de referência expresso como SJR (dB):
# h_c1 = 0,1 W sobre x1 e h_c5 = 0,5 W sobre x5.
SJR_REF_D = float(20 * np.log10(SIS["gul"]["std"][0] / 0.1))
SJR_REF_C = float(20 * np.log10(SIS["gul"]["std"][4] / 0.5))

_ATRATOR = {}


def ponto_no_atrator(nome, rng):
    """Ponto aleatório no atrator livre (amostrado de uma trajetória longa)."""
    if nome not in _ATRATOR:
        from escala import livre
        if nome == "prop":
            _, X = livre(0, np.array([0.1, 0.2, 0.3, 0.1]), P_PROP, 2.5e-4, 200.0, 100.0)
        else:
            _, X = livre(1, np.ones(6), P_GUL, 2e-3, 4000.0, 500.0)
        _ATRATOR[nome] = X[::50].copy()
    A = _ATRATOR[nome]
    return A[rng.integers(len(A))].copy()


def condicao_inicial(nome, modo, rng):
    s = SIS[nome]
    if modo == "artigo":          # x_i(0) = 1, y_i(0) = 15 (Gularte et al.)
        return np.concatenate([np.ones(s["nx"]), 15.0 * np.ones(s["nx"])])
    if modo == "aleatoria":       # mestre no atrator; escravo deslocado de 0,5 desvio
        x0 = ponto_no_atrator(nome, rng)
        y0 = x0 + 0.5 * s["std"] * rng.uniform(-1, 1, s["nx"])
        return np.concatenate([x0, y0])
    raise ValueError(modo)


def tempo_aquisicao(t, xc, yc, amp, janela=0.15):
    """Tempo de aquisição: primeiro instante a partir do qual o RMS móvel
    (janela de 0,15 s, cerca de 10 bits) do erro da portadora fica abaixo de
    a amplitude da mensagem até o fim da simulação."""
    e2 = np.nan_to_num((yc - xc) ** 2, nan=1e30)
    nw = max(1, int(round(janela / (t[1] - t[0]))))
    c = np.cumsum(np.concatenate([[0.0], e2]))
    rms = np.sqrt((c[nw:] - c[:-nw]) / nw)          # janela [i, i+nw)
    fora = np.nonzero(rms > amp)[0]
    if len(fora) == 0:
        return 0.0
    if fora[-1] >= len(rms) - 1:
        return float("nan")
    return float(t[fora[-1] + 1])


def transmite(nome, t_pre=0.0, tipo="gauss", sjr_d=np.inf, sjr_c=np.inf, seed=0,
              ci="artigo", k1=None, k3=None, p_escravo=None, perturb=1.0,
              guarda=False, f_tom=10.0):
    """Simula uma transmissão completa e devolve métricas (e séries, se guarda).

    t_pre : duração do preâmbulo (s); a mensagem ocupa [t_pre, t_pre + 2 s]
    sjr_d : SJR (dB) no canal de sincronização; inf = sem jamming
    sjr_c : SJR (dB) no canal portador da mensagem
    p_escravo : parâmetros do receptor (para testar descasamento de chave)
    """
    s = SIS[nome]
    rng = np.random.default_rng(seed)
    n = int(round((t_pre + cm.T_TOTAL) / cm.DT))
    bits = cm.texto_para_bits()
    m_msg, Tb = cm.mensagem_nrz(bits, s["amp"])
    m = np.zeros(n + 1)
    i0 = int(round(t_pre / cm.DT))
    m[i0:i0 + len(m_msg)] = m_msg[: n + 1 - i0]
    sd = 0.0 if np.isinf(sjr_d) else cm.sigma_por_sjr(s["std"][s["drive"]], sjr_d)
    sc = 0.0 if np.isinf(sjr_c) else cm.sigma_por_sjr(s["std"][s["carrier"]], sjr_c)
    jd = cm.jamming(tipo, sd, n + 1, rng=rng, f_tom=f_tom)
    jc = cm.jamming(tipo, sc, n + 1, rng=rng, f_tom=f_tom)
    z0 = condicao_inicial(nome, ci, rng)
    cfg = s["cfg"].copy(); cfg[0] = perturb
    ps = s["p"] if p_escravo is None else p_escravo
    t, X, Y, U, MH = simulate(s["sid"], z0, s["p"], ps, s["F"],
                              s["k1"] if k1 is None else k1,
                              s["k3"] if k3 is None else k3,
                              cm.DT, n, jd, jc, m, s["carrier"], cfg, 0.0, 1)
    # decodificação na janela da mensagem
    w = (t >= t_pre - 1e-12) & (t < t_pre + cm.T_TOTAL - 1e-12)
    tw = t[w] - t_pre
    out = dict(sistema=nome, t_pre=t_pre, tipo=tipo, sjr_d=sjr_d, sjr_c=sjr_c, seed=seed)
    for met in ("integra", "amostra"):
        bh = cm.decodifica(tw, MH[w], len(bits), Tb, met)
        out[met] = dict(ber_trans=cm.ber(bits, bh, Tb, 0.0, cm.T_TRANS),
                        ber_reg=cm.ber(bits, bh, Tb, cm.T_TRANS),
                        ber_total=cm.ber(bits, bh, Tb),
                        t_decod=cm.tempo_decodificacao(bits, bh, Tb),
                        texto=cm.bits_para_texto(bh))
    mt = m[: len(t)]
    reg = (t >= t_pre + cm.T_TRANS) & w
    out["nrmse_msg"] = float(np.sqrt(np.nanmean((MH[reg] - mt[reg]) ** 2)) / s["amp"])
    out["sinc"] = cm.metricas_sinc(t, X, Y, U, s["std"], t_ss=max(t_pre, cm.T_TRANS))
    out["divergiu"] = bool(np.any(~np.isfinite(Y[-1])))
    out["t_acq"] = tempo_aquisicao(t, X[:, s["carrier"]], Y[:, s["carrier"]], s["amp"])
    if guarda:
        out["serie"] = dict(t=t, X=X, Y=Y, U=U, MH=MH, m=mt, jd=jd[: len(t)], jc=jc[: len(t)],
                            bits=bits, Tb=Tb)
    return out
