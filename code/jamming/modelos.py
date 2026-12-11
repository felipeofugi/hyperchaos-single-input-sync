"""Modelos mestre-escravo para a aplicação de comunicação segura sob jamming.

Dois esquemas, simulados com o mesmo canal, mensagem, decodificador e métricas:

* ``prop``  -- sistema hipercaótico proposto (extensão giroscópica do sistema 36),
              sincronizado por um único controle local em x2:
              u = -k1*e2~ - k3*e2~^3, e2~ = y2 - (x2 + jam_d).
* ``gul``   -- sistema 6D de Gularte et al. (Nonlinear Dyn. 114:1099, 2026),
              com o controle escalar u = -k*e1, e1 = y1 - (x1 + jam_d).

Convenção de tempo: ``t`` é o tempo físico (s). Cada sistema é escrito no seu
tempo nativo tau = F*t, isto é, dx/dt = F*[f(x) + delta(.)] e
dy/dt = F*[f(y) + delta_s(.) + B*u]. Para o sistema proposto as perturbações
são funções do tempo nativo (as mesmas do relatório). Para o de Gularte elas
são funções do tempo físico, como no artigo (ver ``GUL_DIST_INSIDE``).

O jamming e a mensagem são mantidos constantes em cada passo (retenção de
ordem zero), como no artigo de referência (sample-and-hold no passo de
integração).
"""
import numpy as np
from numba import njit

# --------------------------------------------------------------------------
# Parâmetros
# --------------------------------------------------------------------------
# sistema proposto: a b c h m n k r beta d
P_PROP = np.array([16.0, 0.5, 10.0, 6.0, 18.0, 5.0, 3.7, 22.0, -10.0, 1.3])
# Gularte et al. (2026), eq. (4): a b c d eps f g h
P_GUL = np.array([58.0, 2.0, 0.1, 0.1, 8.0 / 30.0, 1.0, 8.21, 24.65])

# Vetor de configuração ``cfg`` passado a ``simulate``:
#   cfg[0] = fator de escala das perturbações (1 = nominal, 0 = sem perturbação)
#   cfg[1] = 1 se as perturbações entram dentro do fator F, 0 se fora
#   cfg[2] = 1 se o controle u entra dentro do fator F, 0 se fora
# O artigo de Gularte et al. não especifica cfg[1] e cfg[2]; a escolha é
# calibrada em calibra_gularte.py contra a Tabela 3 do artigo. Para o sistema
# proposto usa-se sempre cfg[1] = cfg[2] = 1 (escala de tempo pura).


# --------------------------------------------------------------------------
# Campos vetoriais
# --------------------------------------------------------------------------
@njit(cache=True)
def f_prop(x, p, o):
    a, b, c, h, m, n, k, r, be, d = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
    o[0] = -a * x[0] + b * x[1] * x[2] - k * x[1] * x[3]
    o[1] = c * x[1] - h * x[0] * x[2] + r * x[3]
    o[2] = m * x[1] * x[1] - n * x[2]
    o[3] = -d * x[3] + (h / b) * k * x[0] * x[1] + be * x[1]


@njit(cache=True)
def jac_prop(x, p, J):
    a, b, c, h, m, n, k, r, be, d = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9]
    g = h / b
    J[0, 0] = -a; J[0, 1] = b * x[2] - k * x[3]; J[0, 2] = b * x[1]; J[0, 3] = -k * x[1]
    J[1, 0] = -h * x[2]; J[1, 1] = c; J[1, 2] = -h * x[0]; J[1, 3] = r
    J[2, 0] = 0.0; J[2, 1] = 2 * m * x[1]; J[2, 2] = -n; J[2, 3] = 0.0
    J[3, 0] = g * k * x[1]; J[3, 1] = g * k * x[0] + be; J[3, 2] = 0.0; J[3, 3] = -d


@njit(cache=True)
def f_gul(x, p, o):
    a, b, c, d, ep, f, g, h = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    o[0] = -x[0] + a * x[1] - b * x[3] - c * x[4]
    o[1] = d * (x[0] - x[1] - x[0] * x[2])
    o[2] = -ep * x[2] + d * x[0] * x[1]
    o[3] = -f * x[3] + d * x[0]
    o[4] = -x[4] + g * x[0] + b * x[5]
    o[5] = -f * x[5] - h * x[3] - d * x[4]


@njit(cache=True)
def jac_gul(x, p, J):
    a, b, c, d, ep, f, g, h = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    for i in range(6):
        for j in range(6):
            J[i, j] = 0.0
    J[0, 0] = -1.0; J[0, 1] = a; J[0, 3] = -b; J[0, 4] = -c
    J[1, 0] = d * (1.0 - x[2]); J[1, 1] = -d; J[1, 2] = -d * x[0]
    J[2, 0] = d * x[1]; J[2, 1] = d * x[0]; J[2, 2] = -ep
    J[3, 0] = d; J[3, 3] = -f
    J[4, 0] = g; J[4, 4] = -1.0; J[4, 5] = b
    J[5, 3] = -h; J[5, 4] = -d; J[5, 5] = -f


# --------------------------------------------------------------------------
# Perturbações
# --------------------------------------------------------------------------
@njit(cache=True)
def dist_prop_m(tau, s, o):
    """Perturbação do mestre proposto (tempo nativo), igual à do relatório."""
    o[0] = s * 0.20 * np.sin(3.0 * tau)
    o[1] = s * 0.30 * np.cos(2.0 * tau)
    o[2] = s * 0.50 * np.sin(tau + 0.3)
    o[3] = s * 0.20 * np.cos(5.0 * tau)


@njit(cache=True)
def dist_prop_s(tau, s, o):
    """Perturbação do escravo proposto (tempo nativo), igual à do relatório."""
    o[0] = s * 0.30 * np.cos(4.0 * tau)
    o[1] = s * (0.20 * np.sin(7.0 * tau) + 0.20 * np.sin(1.3 * tau))
    o[2] = s * 0.40 * np.cos(2.5 * tau)
    o[3] = s * 0.30 * np.sin(3.3 * tau + 1.0)


@njit(cache=True)
def _sq(th):  # MATLAB square: +1 na primeira metade do período
    return 1.0 if (th % (2 * np.pi)) < np.pi else -1.0


@njit(cache=True)
def _saw(th):  # MATLAB sawtooth: rampa de -1 a 1
    return 2.0 * ((th / (2 * np.pi)) % 1.0) - 1.0


@njit(cache=True)
def dist_gul_m(t, s, o):
    """Perturbações h_x do mestre em Gularte et al. (2026), tempo físico."""
    pi = np.pi
    o[0] = s * (2.75 * np.sin(5 * pi * t) + 2.1 * np.sin(10 * pi * t) + 0.9 * _sq(15 * pi * t) - 0.5 * _saw(20 * pi * t))
    o[1] = s * (0.3 * np.sin(7 * pi * t) - 0.25 * np.cos(7 * pi * t) - 0.15 * _saw(11 * pi * t))
    o[2] = s * (0.5 * np.cos(8 * pi * t) + 0.275 * np.cos(20 * pi * t) + 0.125 * _sq(25 * pi * t))
    o[3] = s * (0.45 * np.sin(4 * pi * t) - 0.3 * np.cos(9 * pi * t) + 0.2 * np.cos(11 * pi * t))
    o[4] = s * (5.75 * np.cos(7 * pi * t) - 4.5 * np.cos(12 * pi * t) - 2.2 * _sq(15 * pi * t))
    o[5] = s * (4.75 * np.sin(10 * pi * t) + 3.5 * np.cos(20 * pi * t) + 2.25 * _saw(14 * pi * t))


@njit(cache=True)
def dist_gul_s(t, s, o):
    """Perturbações h_y do escravo em Gularte et al. (2026), tempo físico."""
    pi = np.pi
    o[0] = s * (3.0 * np.sin(5 * pi * t) + 2.25 * np.cos(11 * pi * t) + _sq(15 * pi * t))
    o[1] = s * (0.35 * np.sin(6 * pi * t) - 0.2 * np.cos(8 * pi * t) - 0.1 * _saw(11 * pi * t))
    o[2] = s * (0.55 * np.cos(8 * pi * t) + 0.3 * np.cos(22 * pi * t) + 0.25 * _sq(26 * pi * t) - 0.15 * _saw(21 * pi * t))
    o[3] = s * (0.6 * np.sin(9 * pi * t) - 0.25 * np.cos(21 * pi * t) - 0.15 * _saw(15 * pi * t))
    o[4] = s * (5.5 * np.sin(4 * pi * t) + 4.1 * np.cos(9 * pi * t) + 1.8 * np.cos(11 * pi * t))
    o[5] = s * (4.0 * np.cos(6 * pi * t) - 3.75 * np.cos(12 * pi * t) - 2.05 * _sq(16 * pi * t))


# --------------------------------------------------------------------------
# Lado direito acoplado z = [x, y]  (derivada em relação ao tempo físico)
# --------------------------------------------------------------------------
@njit(cache=True)
def rhs_prop(t, z, pm, ps, F, k1, k3, jd, cfg, out, buf):
    fx = buf[0]; fy = buf[1]; dm = buf[2]; dsl = buf[3]
    tau = F * t
    f_prop(z[0:4], pm, fx)
    f_prop(z[4:8], ps, fy)
    dist_prop_m(tau, cfg[0], dm)
    dist_prop_s(tau, cfg[0], dsl)
    et = z[5] - (z[1] + jd)            # e2~ = y2 - x2 medido
    u = -k1 * et - k3 * et * et * et
    for i in range(4):
        out[i] = F * (fx[i] + dm[i])
        out[4 + i] = F * (fy[i] + dsl[i])
    out[5] += F * u
    return u


@njit(cache=True)
def rhs_gul(t, z, pm, ps, F, k1, k3, jd, cfg, out, buf):
    fx = buf[0]; fy = buf[1]; dm = buf[2]; dsl = buf[3]
    f_gul(z[0:6], pm, fx)
    f_gul(z[6:12], ps, fy)
    dist_gul_m(t, cfg[0], dm)
    dist_gul_s(t, cfg[0], dsl)
    e1 = z[6] - (z[0] + jd)            # e1 = y1 - x1 - h_c1
    u = -k1 * e1 - k3 * e1 * e1 * e1   # artigo: k3 = 0
    for i in range(6):
        if cfg[1] > 0.5:
            out[i] = F * (fx[i] + dm[i])
            out[6 + i] = F * (fy[i] + dsl[i])
        else:
            out[i] = F * fx[i] + dm[i]
            out[6 + i] = F * fy[i] + dsl[i]
    if cfg[2] > 0.5:
        out[6] += F * u
    else:
        out[6] += u
    return u


# --------------------------------------------------------------------------
# Integrador RK4 de passo fixo com jamming/mensagem em retenção de ordem zero
# --------------------------------------------------------------------------
@njit(cache=True)
def simulate(sysid, z0, pm, ps, F, k1, k3, dt, nsteps, jam_d, jam_c, msg,
             cidx, cfg, ton, dec):
    """Integra mestre+escravo e devolve séries decimadas.

    sysid : 0 = proposto, 1 = Gularte
    jam_d : jamming no canal de sincronização (um valor por passo)
    jam_c : jamming no canal portador da mensagem (um valor por passo)
    msg   : mensagem m(t) por passo
    cidx  : índice do estado portador (mascaramento s = x_cidx + m)
    cfg   : configuração (ver topo do arquivo)
    ton   : instante (s) em que o controle é ligado
    dec   : fator de decimação da saída
    Saída : t, x, y, u, mhat  (mhat = s_recebido - y_cidx)
    """
    nx = z0.shape[0] // 2
    M = 2 * nx
    nout = nsteps // dec + 1
    T = np.zeros(nout); X = np.zeros((nout, nx)); Y = np.zeros((nout, nx))
    U = np.zeros(nout); MH = np.zeros(nout)
    z = z0.copy()
    k1v = np.zeros(M); k2v = np.zeros(M); k3v = np.zeros(M); k4v = np.zeros(M); tmp = np.zeros(M)
    buf = np.zeros((4, nx))
    io = 0
    for i in range(nsteps + 1):
        t = i * dt
        jd = jam_d[i] if i < jam_d.shape[0] else 0.0
        g1 = k1 if t >= ton else 0.0
        g3 = k3 if t >= ton else 0.0
        if sysid == 0:
            u = rhs_prop(t, z, pm, ps, F, g1, g3, jd, cfg, k1v, buf)
        else:
            u = rhs_gul(t, z, pm, ps, F, g1, g3, jd, cfg, k1v, buf)
        if i % dec == 0:
            T[io] = t
            for j in range(nx):
                X[io, j] = z[j]; Y[io, j] = z[nx + j]
            U[io] = u
            jc = jam_c[i] if i < jam_c.shape[0] else 0.0
            mm = msg[i] if i < msg.shape[0] else 0.0
            MH[io] = z[cidx] + mm + jc - z[nx + cidx]
            io += 1
        if i == nsteps:
            break
        for j in range(M):
            tmp[j] = z[j] + 0.5 * dt * k1v[j]
        if sysid == 0:
            rhs_prop(t + 0.5 * dt, tmp, pm, ps, F, g1, g3, jd, cfg, k2v, buf)
        else:
            rhs_gul(t + 0.5 * dt, tmp, pm, ps, F, g1, g3, jd, cfg, k2v, buf)
        for j in range(M):
            tmp[j] = z[j] + 0.5 * dt * k2v[j]
        if sysid == 0:
            rhs_prop(t + 0.5 * dt, tmp, pm, ps, F, g1, g3, jd, cfg, k3v, buf)
        else:
            rhs_gul(t + 0.5 * dt, tmp, pm, ps, F, g1, g3, jd, cfg, k3v, buf)
        for j in range(M):
            tmp[j] = z[j] + dt * k3v[j]
        if sysid == 0:
            rhs_prop(t + dt, tmp, pm, ps, F, g1, g3, jd, cfg, k4v, buf)
        else:
            rhs_gul(t + dt, tmp, pm, ps, F, g1, g3, jd, cfg, k4v, buf)
        for j in range(M):
            z[j] += dt / 6.0 * (k1v[j] + 2 * k2v[j] + 2 * k3v[j] + k4v[j])
        if not np.isfinite(z[nx]):
            # divergiu: preenche o restante com NaN
            for r in range(io, nout):
                T[r] = r * dec * dt; MH[r] = np.nan; U[r] = np.nan
                for j in range(nx):
                    X[r, j] = np.nan; Y[r, j] = np.nan
            break
    return T, X, Y, U, MH


# --------------------------------------------------------------------------
# Espectro de Lyapunov (sem perturbação, tempo nativo) para calibrar escalas
# --------------------------------------------------------------------------
@njit(cache=True)
def _var_rhs(sysid, s, p, n, out, fx, J):
    """Sistema + equação variacional: s = [x, Q(:,0), ..., Q(:,n-1)]."""
    x = s[0:n]
    if sysid == 0:
        f_prop(x, p, fx); jac_prop(x, p, J)
    else:
        f_gul(x, p, fx); jac_gul(x, p, J)
    for i in range(n):
        out[i] = fx[i]
    for q in range(n):
        for i in range(n):
            v = 0.0
            for j in range(n):
                v += J[i, j] * s[n + q * n + j]
            out[n + q * n + i] = v


@njit(cache=True)
def lyapunov(sysid, x0, p, h, ttr, T):
    """Espectro de Lyapunov (Benettin): RK4 no sistema + variacional e
    reortonormalização de Gram-Schmidt a cada passo."""
    n = x0.shape[0]
    M = n + n * n
    s = np.zeros(M)
    for i in range(n):
        s[i] = x0[i]
        s[n + i * n + i] = 1.0
    k1 = np.zeros(M); k2 = np.zeros(M); k3 = np.zeros(M); k4 = np.zeros(M); tmp = np.zeros(M)
    fx = np.zeros(n); J = np.zeros((n, n))
    acc = np.zeros(n)
    ntr = int(ttr / h); nT = int(T / h)
    for it in range(ntr + nT):
        _var_rhs(sysid, s, p, n, k1, fx, J)
        for j in range(M): tmp[j] = s[j] + 0.5 * h * k1[j]
        _var_rhs(sysid, tmp, p, n, k2, fx, J)
        for j in range(M): tmp[j] = s[j] + 0.5 * h * k2[j]
        _var_rhs(sysid, tmp, p, n, k3, fx, J)
        for j in range(M): tmp[j] = s[j] + h * k3[j]
        _var_rhs(sysid, tmp, p, n, k4, fx, J)
        for j in range(M): s[j] += h / 6.0 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
        # Gram-Schmidt modificado
        for q in range(n):
            o = n + q * n
            for r in range(q):
                orr = n + r * n
                d = 0.0
                for i in range(n): d += s[o + i] * s[orr + i]
                for i in range(n): s[o + i] -= d * s[orr + i]
            nr = 0.0
            for i in range(n): nr += s[o + i] * s[o + i]
            nr = np.sqrt(nr)
            for i in range(n): s[o + i] /= nr
            if it >= ntr:
                acc[q] += np.log(nr)
    return acc / T
