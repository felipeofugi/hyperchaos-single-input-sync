"""Compare the numbers reported in the paper with the values recomputed from data/.

Each line gives the paper item, the value printed in the paper, the value obtained
from the data in this repository, and a status:
  OK       equal to the printed value at its printed precision
  DIFF     different at the printed precision
  ~OK      approximate statement in the paper ("about", "approximately"), within the stated tolerance
  ~DIFF    approximate statement not met within the stated tolerance
  MISSING  the data file needed for the item is missing (step not run)

Output: printed and written to data/paper_values_check.txt
Usage:  python code/check_paper_values.py
"""
import json, os, re
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = lambda *p: os.path.join(ROOT, "data", *p)
LINES, COUNT = [], {}


def out(s=""):
    print(s)
    LINES.append(s)


def section(title):
    out()
    out("== " + title)


def _unit(s):
    """Half of the last printed digit of a number written as in the paper (e.g. '7.72e5', '0.0157')."""
    s = s.strip().lstrip("+-")
    mant, _, exp = s.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10 ** (-dec) * 10 ** (int(exp) if exp else 0)


def _fmt(v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "nan"
    a = abs(v)
    return "%.4g" % v if (a == 0 or 1e-3 <= a < 1e5) else "%.3e" % v


def _status(st):
    COUNT[st] = COUNT.get(st, 0) + 1
    return st


def chk(label, paper, value, approx=None):
    """paper: string as printed. approx: None (exact at printed precision) or relative tolerance."""
    if value is None:
        out("  %-58s paper %-12s %-14s %s" % (label, paper, "-", _status("MISSING")))
        return
    if isinstance(value, str):
        st = "OK" if value == paper else "DIFF"
    else:
        p = float(paper)
        if approx is None:
            st = "OK" if abs(value - p) <= _unit(paper) * (1 + 1e-9) + 1e-15 else "DIFF"
        else:
            st = "~OK" if abs(value - p) <= approx * abs(p) + _unit(paper) else "~DIFF"
    out("  %-58s paper %-12s repro %-14s %s" % (label, paper, _fmt(value), _status(st)))


def note(label, text):
    out("  %-58s %s" % (label, text))


def load_json(*p):
    try:
        return json.load(open(D(*p)))
    except FileNotFoundError:
        return None


def load_txt(*p, **kw):
    try:
        return np.loadtxt(D(*p), **kw)
    except (FileNotFoundError, OSError):
        return None


def read(*p):
    try:
        return open(D(*p)).read()
    except FileNotFoundError:
        return None


def num(rx, text, i=1):
    if text is None:
        return None
    m = re.search(rx, text)
    return float(m.group(i)) if m else None


# =============================================================================
section("Section II-A: base system (system 36 of Singh & Roy, 2018)")
txt = read("system", "base_lyapunov.txt")
if txt:
    L = np.array([[float(v) for v in re.search(r"LE=\s*(\S+)\s+(\S+)\s+(\S+)", l).groups()]
                  for l in txt.splitlines() if "LE=" in l])
    m = L.mean(0)
    for i, p in enumerate(["1.292", "0.000", "-12.292"]):
        chk("Lyapunov exponent lambda_%d (mean of %d ICs, T=1e4)" % (i + 1, len(L)), p, m[i])
    chk("sum of exponents = divergence -a+c-n", "-11", round(m.sum(), 3))
else:
    chk("base-system exponents", "1.292", None)
S50 = read("system", "screen50.txt")
if S50:
    l36 = [l for l in S50.splitlines() if l.startswith("36 ")]
    note("screening, system 36 (h=1e-3, T=500)", l36[0] if l36 else "missing")

section("Table I: equilibria and eigenvalues")
E = load_json("system", "equilibria.json")
paper_eq = {"E0": (["0", "0", "0", "0"], ["4.35", "-5", "-16"], ["13.71"]),
            "E1": (["0.219", "1.118", "4.497", "-0.239"], ["12.13", "-8.10", "-8.16"], ["18.18"]),
            "E2": (["0.518", "20.55", "1520.1", "205.3"], ["159.9", "-0.81", "-331.4"], ["394.1"])}
if E:
    chk("number of real roots of the quartic", "2", float(E["real_roots_of_quartic"]))
    for q in E["equilibria"]:
        xs, res, ims = paper_eq[q["name"]]
        for j, p in enumerate(xs):
            chk("%s: x_%d" % (q["name"], j + 1), p, q["x"][j])
        re_ = sorted(set(round(v, 6) for v in q["eig_re"]), reverse=True)
        for p in res:
            chk("%s: eigenvalue (real part)" % q["name"], p, min(re_, key=lambda v: abs(v - float(p))))
        chk("%s: eigenvalue (imaginary part)" % q["name"], ims[0], max(abs(v) for v in q["eig_im"]))
        chk("%s unstable" % q["name"], "True", str(q["unstable"]))
else:
    chk("Table I", "-", None)

section("Eq. (5), Fig. 2: Lyapunov spectrum and Kaplan-Yorke dimension")
LY = load_json("system", "lyap_longo.json")
if LY:
    for i, p in enumerate(["2.377", "0.674", "0.000", "-15.351"]):
        chk("lambda_%d (mean of 3 ICs, T=1e4)" % (i + 1), p, LY["media"][i])
    chk("largest standard deviation across ICs (< 0.02)", "0.02", max(LY["dp"]), approx=0.5)
    chk("sum of exponents", "-12.300", sum(LY["media"]))
    chk("D_KY", "3.199", LY["dky"])
else:
    chk("Eq. (5)", "-", None)

section("Section II-C, Fig. 3: parameter range (r)")
Lr = load_txt("system", "ly_r.txt")
if Lr is not None:
    r, l1, l2 = Lr[:, 0], Lr[:, 1], Lr[:, 2]
    hyp = r[l2 > 0.05]
    chk("hyperchaos (lambda_2 > 0.05): lower end of the band", "19.1", hyp.min(), approx=0.01)
    chk("hyperchaos (lambda_2 > 0.05): upper end of the band", "29.9", hyp.max(), approx=0.01)
    band = (r >= hyp.min()) & (r <= hyp.max())
    note("r in the band with lambda_2 <= 0.05 (narrow windows)", " ".join("%.1f" % v for v in r[band & (l2 <= 0.05)]))
    note("r > 29.9 with 0.02 < lambda_2 <= 0.05 (marginal)", " ".join("%.1f" % v for v in r[(r > 29.9) & (l2 > 0.02)]))
    chk("largest lambda_2", "0.79", l2.max())
    chk("r at the largest lambda_2", "22.3", r[np.argmax(l2)], approx=0.01)
    cha = r[(r > 15) & (l1 > 0.02)].min()
    per = r[(r < cha) & (np.abs(l1) < 0.02)]
    j = len(per) - 1
    while j > 0 and per[j] - per[j - 1] < 0.15:      # contiguous periodic interval ending at the onset of chaos
        j -= 1
    chk("periodic (lambda_1 ~ 0): lower end", "5.2", per[j])
    chk("periodic (lambda_1 ~ 0): upper end", "17.8", per.max())
    chk("chaotic from", "17.9", cha)
    note("periodic windows (|lambda_1| < 0.02) inside the chaotic range", " ".join("%.1f" % v for v in r[(r > cha) & (np.abs(l1) < 0.02)]))
    chk("nominal r = 22 is hyperchaotic (lambda_2 at r = 22)", "0.6", l2[np.argmin(abs(r - 22))], approx=0.5)
else:
    chk("Fig. 3 data", "-", None)
MS = load_json("system", "multistability.json")
if MS:
    chk("multistability, (k, d) = (3.5, 1.25): ICs of 40 on the hyperchaotic attractor", "27", MS["counts"].get("hyperchaotic", 0))
    chk("multistability: ICs of 40 on the periodic orbit", "7", MS["counts"].get("regular", 0))
    chk("multistability: ICs of 40 on a chaotic, nonhyperchaotic set", "6", MS["counts"].get("chaotic", 0))
else:
    chk("multistability.json", "-", None)
# porto linear: maior taxa de crescimento de H no plano (x2, x4)
chk("largest growth rate of H in the (x2, x4) plane with the port", "25.2",
    2 * np.linalg.eigvalsh(np.array([[10.0, 6.0], [6.0, -1.3]])).max())

# =============================================================================
section("Section III, Theorem 1, Table II, Appendix A: absorbing set")
RB = load_json("absorbing", "regions_best.json")
if RB:
    chk("sigma", "8", RB["sigma"]); chk("s*", "0.035", RB["sstar"]); chk("c_E", "6.8129e-5", RB["a"])
    chk("chi", "0.72", RB["lam"]); chk("c_1(8)", "1.4252", RB["c1"])
    chk("E*", "2.36115e6", RB["Estar"]); chk("epsilon_0", "2.72e-4", RB["eps0"])
    chk("M1 (rigorous)", "534.8", RB["M1"]); chk("M2 = M4 (rigorous)", "1852.6", RB["M2"])
    chk("M3 (rigorous)", "1.236e7", RB["M3"]); chk("E_abs", "3.432e6", RB["Eabs"])
    chk("nu_delta", "0.781", RB["D"]); chk("nu_G", "36.94", RB["cnG"])
    chk("g_*", "593.05", RB["gmid"]); chk("E_req", "7.865e5", RB["Ereq"])
    chk("bound of dV_B/dt divided by E at E*", "-0.0233", RB["boundB_over_E"])
    chk("bound of dV_A/dt divided by E at E*", "-2.72e-4", RB["boundA_over_E"])
    chk("g_G = 17.692/sqrt(3)", "10.2145", 17.692 / np.sqrt(3))
    note("Step 6: V*/chi + g_G/c_E (paper: < E_abs = 3.432e6)",
         "%.4e" % ((RB["Estar"] + 0.11 * RB["sigma"]) / RB["lam"] + 17.692 / np.sqrt(3) / RB["a"]))
else:
    chk("regions_best.json", "-", None)
C = read("absorbing", "const_log.txt")
chk("max |Pi| on the unit sphere (rounded up)", "30.692", num(r"mosc=(\S+)", C))
chk("max |-396 u x2 + 156.8 u x4| on the unit sphere", "212.96", num(r"mH2=(\S+)", C))
chk("max |G| on the unit sphere (rounded up)", "17.692", num(r"mG=(\S+)", C))
chk("max |dE/dt| (no disturbance) on the unit sphere", "32", num(r"mEd=(\S+)", C))
chk("max |C| on the unit sphere (numerical, <= 18)", "18", num(r"mH3=(\S+)", C), approx=0.01)
chk("SOS certificate of |C| <= 18: min. eigenvalue of Gram", "22.8", num(r"tau\* =\s*(\S+)", read("absorbing", "sos_mh3_log.txt")))
SY = read("absorbing", "symcheck_log.txt")
chk("identity for dV_A/dt (symbolic)", "True", None if SY is None else re.search(r"dV_A identity: (\w+)", SY).group(1))
chk("identity for dV_B/dt (symbolic)", "True", None if SY is None else re.search(r"dV_B identity: (\w+)", SY).group(1))
chk("Remark 1: max D+V/E over 4e5 random states", "-0.10", num(r"over samples =\s*(\S+)", read("absorbing", "samplecheck_log.txt")))
TH = read("absorbing", "threshold_log.txt")
if TH:
    rows = [(float(a), float(b)) for a, b in re.findall(r"E=(\S+)\s+max dV/dt / E = (\S+)", TH)]
    neg = [e for e, v in rows if v < 0]
    note("Remark 1: V decreases everywhere only for E >~ 1e6", "sampled max dV/dt/E < 0 for E >= %s" % (_fmt(min(neg)) if neg else "none"))
P2 = read("absorbing", "prop2_log.txt")
if P2:
    chk("Prop. 2: q12 cancels in gamma1 + 12 gamma2", "True", re.search(r"q12 eliminado: (\w+)", P2).group(1))
    chk("Prop. 2: axis coefficients (x1 axis)", "True", re.search(r"eixo x1: (True|False)", P2).group(1))
    chk("Prop. 2: axis coefficients (x2 axis)", "True", re.search(r"eixo x2: (True|False)", P2).group(1))
    chk("Prop. 2: feasible points in random search", "0", num(r"esperado 0\):\s*(\d+)", P2))
else:
    chk("Prop. 2 check", "-", None)
SOS_PAPER = {6: "(paper: between -2.7e-4 and -5e-5, no certificate)",
             8: "(paper: between -1.4e-5 and -1.7e-6, inconclusive)"}
for Dg in (6, 8):
    T = read("absorbing", "sos_margins_D%d.txt" % Dg)
    if T:
        taus = [float(v) for v in re.findall(r"tau=(\S+)", T) if v != "None"]
        note("SOS search, weighted degree %d: margins tau*" % Dg, " ".join("%.2e" % v for v in taus)
             + "  " + SOS_PAPER[Dg])
    else:
        note("SOS search, weighted degree %d" % Dg, "not run (WITH_SOS=1 ./reproduce.sh absorbing)")
MB = load_txt("system", "master_box_runs.txt")
if MB is not None:
    sup = [np.abs(MB[:, 1:3]).max(), np.abs(MB[:, 3:5]).max(), MB[:, 6].max(), np.abs(MB[:, 7:9]).max()]
    for i, p in enumerate(["2.91", "17.29", "235.6", "22.80"]):
        chk("Table II, observed supremum M_%d (%d runs)" % (i + 1, len(MB)), p, sup[i])
    note("Table II, design box (3.5, 20, 272, 26) vs 1.15 x supremum", "(%s)" % ", ".join("%.4g" % (1.15 * v) for v in sup))
else:
    chk("Table II observed box", "-", None)

# =============================================================================
section("Section IV, Table III: constants of Theorems 2-4")
T3 = load_json("sync", "theory3.json")
if T3:
    chk("p3 (minimizes kappa1*)", "10.5", T3["p3"])
    chk("kappa1*", "7.72e5", T3["K1min"]); chk("kappa3*", "7258", T3["K3min"])
    chk("adopted kappa1", "1.2e6", T3["K1"]); chk("adopted kappa3", "7600", T3["K3"])
    chk("lambda_min(Q)", "1.281", T3["eta=0"]["lamQ"]); chk("mu", "0.623", T3["eta=0"]["mu"])
    chk("rho_bar (eta = 0)", "14.61", T3["eta=0"]["rho_bar"]); chk("rho_bar (eta = 0.01)", "334.7", T3["eta=0.01"]["rho_bar"])
    for eta, ps in (("0", ["0.513", "7.4e-4", "0.286", "1.78"]), ("0.01", ["3.92", "0.0157", "2.44", "13.6"])):
        for i, p in enumerate(ps):
            chk("Theorem 3 bound eps_%d (eta = %s)" % (i + 1, eta), p, T3["eta=%s" % eta]["eps"][i])
else:
    chk("theory3.json", "-", None)
RG = load_json("sync", "rigorous_gain.json")
chk("Remark 2: kappa1* with the rigorous box", "5.1e13", None if RG is None else RG["K1min"])
chk("Remark 2: kappa3 with the rigorous box", "5.9e7", None if RG is None else RG["K3min"])
LF, LS = load_json("sync", "lmi_final.json"), load_json("sync", "lmi_stage1.json")
if LF and LS:
    v = LF["relatorio|0.62"]
    chk("LMI, alpha = 0.62: minimal kappa1 with diagonal P", "1.14e6", v["k1_diag"])
    chk("LMI, alpha = 0.62: minimal kappa1 with P34", "5.59e5", v["sol"]["k1"] / 1.02)   # lmi_final.py stores 1.02 x optimum
    v1 = LF["relatorio|0.1"]
    chk("LMI, alpha = 0.1: minimal kappa1 with diagonal P", "8.20e5", v1["k1_diag"])
    chk("LMI, alpha = 0.1: minimal kappa1 with P34", "3.81e5", v1["sol"]["k1"] / 1.02)
    for al in ("0.1", "0.25", "0.5", "0.62"):
        va = LF["relatorio|%s" % al]
        chk("LMI halves the gain: ratio P34/diagonal, alpha = %s" % al, "0.5", va["sol"]["k1"] / 1.02 / va["k1_diag"], approx=0.1)
    w = LS["relatorio|0.62|frac=0.1|eta=0.0"]
    chk("design margin over the LMI optimum, %", "12", 100 * (w["k1"] / (v["sol"]["k1"] / 1.02) - 1))
    chk("Theorem 4 design kappa1", "6.27e5", w["k1"]); chk("Theorem 4 design kappa3", "3511", w["k3"])
    for eta, ps in (("0.0", ["0.924", "0.0025", "0.546", "3.20"]), ("0.01", ["3.03", "0.0184", "2.84", "10.6"])):
        e = LS["relatorio|0.62|frac=0.1|eta=%s" % eta]["eps"]
        for i, p in enumerate(ps):
            chk("Theorem 4 bound eps_%d (eta = %s)" % (i + 1, eta), p, e[i])
    note("LMI verified at the 16 vertices / 2e4 samples", "max eig = %.2e / %.2e (must be <= 0)" % (v["maxeig_vertices"], v["maxeig_samples"]))
else:
    chk("lmi_final.json / lmi_stage1.json", "-", None)

section("Section V-B, Table III (observed) and Fig. 4: gains of Theorem 2")
for tag, f, ps in (("no noise", "simA_semruido.txt", ["0.0377", "3.2e-5", "0.153", "0.151"]),
                   ("uniform, eta = 0.01", "simA_uniforme.txt", ["0.0382", "0.0100", "0.174", "0.150"]),
                   ("bias eta = 0.01", "simA_vies.txt", ["0.0518", "0.0100", "0.283", "0.170"])):
    A = load_txt("sync", f)
    if A is None:
        chk("observed errors, " + tag, "-", None)
        continue
    m = A[:, 0] > 8
    for i, p in enumerate(ps):
        chk("max |e_%d| for t > 8, %s" % (i + 1, tag), p, np.abs(A[m, i + 1]).max())
    if f == "simA_uniforme.txt":
        chk("peak of |u| at activation", "3.6e7", np.abs(A[:, 5]).max())
        chk("max |u| in steady state (t > 8)", "2.4e4", np.abs(A[m, 5]).max(), approx=0.05)

section("Section V-C, Table IV: practical gain kappa1 = 500, kappa3 = 1 (RMS for t > 20)")
paper_t4 = {"0": ["0.0059", "0.0098", "0.096", "0.030", "4.89"], "0.01": ["0.0059", "0.0102", "0.095", "0.030", "5.33"],
            "0.05": ["0.0062", "0.0172", "0.110", "0.031", "11.8"], "0.1": ["0.0070", "0.0300", "0.155", "0.034", "22.0"],
            "0.2": ["0.0095", "0.0575", "0.275", "0.045", "43.1"]}
for eta, ps in paper_t4.items():
    A = load_txt("sync", "simC_eta%s.txt" % eta)
    if A is None:
        chk("Table IV, eta = " + eta, "-", None)
        continue
    m = A[:, 0] > 20
    vals = list(np.sqrt((A[m, 1:6] ** 2).mean(0)))
    for i, p in enumerate(ps):
        chk("eta = %-4s RMS %s" % (eta, ["e1", "e2", "e3", "e4", "u"][i]), p, vals[i])
A = load_txt("sync", "simC_eta0.01.txt")
if A is not None:
    t = A[:, 0]
    def settle(i, thr):
        bad = np.nonzero((t >= 1.0) & (np.abs(A[:, i]) >= thr))[0]
        return t[bad[-1]] if len(bad) else 1.0
    chk("Fig. 6: |e1|, |e2| < 0.3 for t > (control on at t = 1)", "1.09", max(settle(1, 0.3), settle(2, 0.3)))
    note("Fig. 6: y4, y3 follow within ~0.6 and ~1 time unit", "last |e4| >= 0.3 at t = %.2f, last |e3| >= 1 at t = %.2f"
         % (settle(4, 0.3), settle(3, 1.0)))

section("Section V-C, Fig. 5: gain sweep, conditional exponent, random initial conditions")
CL = load_txt("sync", "cle.txt")
if CL is not None:
    k, l = CL[:, 0], CL[:, 1]
    j = np.nonzero((l[:-1] > 0) & (l[1:] <= 0))[0][0]
    kc = k[j] + (k[j + 1] - k[j]) * l[j] / (l[j] - l[j + 1])
    chk("largest conditional exponent < 0 for kappa1 >~", "18", kc, approx=0.1)
RI = read("sync", "random_ic.txt")
if RI:
    res = {float(a): (int(b), int(c)) for a, b, c in re.findall(r"K1=(\S+) synchronized (\d+)/(\d+)", RI)}
    chk("control from t = 0: synchronized runs, all kappa1 >= 50", "12/12", "%d/%d" % (min(v[0] for kk, v in res.items() if kk >= 50), 12))
    chk("control from t = 0: synchronized runs, all kappa1 <= 40", "0/12", "%d/%d" % (max(v[0] for kk, v in res.items() if kk <= 40), 12))
    note("synchronized runs per kappa1", ", ".join("%g:%d" % (kk, v[0]) for kk, v in sorted(res.items())))
GS = read("sync", "gain_sweep.txt")
if GS:
    G = [l.split() for l in GS.splitlines()]
    K = np.array([float(g[0].split("=")[1]) for g in G]); rms = np.array([[float(g[j]) for j in range(7, 11)] for g in G])
    ok = rms[:, 2] < 1
    note("gain sweep: kappa1 with the smallest RMS errors (paper: e1, e4 ~200-500)",
         ", ".join("e%d:%g" % (i + 1, K[ok][np.argmin(rms[ok, i])]) for i in range(4)))
    note("gain sweep: failed synchronization (fixed IC)", ", ".join("%g" % v for v in K[~ok]))
if T3:
    chk("ratio kappa1*/kappa1_emp = 7.7e5/50", "1.5e4", T3["K1min"] / 50)

# =============================================================================
section("Section V-D, Table V: configuration of the two schemes")
ES, CE = load_json("jamming", "escala.json"), load_json("jamming", "cenario.json")
if ES and CE:
    P, Gu = ES["prop"], ES["gul"]
    for i, p in enumerate(["0.094", "0.000", "-0.545", "-1.018", "-1.138", "-1.759"]):
        chk("benchmark lambda_%d (native time)" % (i + 1), p, Gu["lyap"][i])
    chk("benchmark D_KY", "2.17", Gu["dky"])
    chk("proposed D_KY (Eq. (5) value)", "3.20", LY["dky"] if LY else None)
    chk("time scaling F (proposed)", "0.446", ES["F_prop"])
    chk("f90 sync. channel, proposed (x2), Hz", "14.1", P["f90_Hz"][1]); chk("f90 sync. channel, benchmark (x1), Hz", "14.1", Gu["f90_Hz"][0])
    chk("f90 carrier, proposed (x1), Hz", "15.2", P["f90_Hz"][0]); chk("f90 carrier, benchmark (x5), Hz", "13.7", Gu["f90_Hz"][4])
    chk("lambda_1 in physical time, proposed (Eq. (5) x F), 1/s", "1.06", LY["media"][0] * ES["F_prop"] if LY else None); chk("lambda_1 in physical time, benchmark, 1/s", "5.62", Gu["lyap_por_s"][0])
    chk("carrier std, proposed", "0.833", P["std"][0]); chk("carrier std, benchmark", "44.70", Gu["std"][4])
    chk("message amplitude |m|, proposed", "0.0186", CE["amp"]["prop"])
    chk("|m|/std(x_c) = 1/44.7, in dB", "-33", 20 * np.log10(1 / Gu["std"][4]), approx=0.02)
    chk("published jamming level as SJR, sync. channel (dB)", "39", CE["sjr_ref"][0], approx=0.02)
    chk("published jamming level as SJR, carrier channel (dB)", "39", CE["sjr_ref"][1], approx=0.02)
    chk("initial carrier error of scenario A / std(x1), proposed", "17", 14 / P["std"][0], approx=0.03)
    chk("initial carrier error of scenario A / std(x5), benchmark", "0.3", 14 / Gu["std"][4])
else:
    chk("escala.json / cenario.json", "-", None)
GA = load_json("jamming", "ganho.json")
if GA:
    gp = [l for l in GA["prop"] if l["k"] == 500][0]["mc"]; gg = [l for l in GA["gul"] if l["k"] == 100][0]["mc"]
    chk("item 6: carrier error / std(x_c), proposed, %", "0.93", 100 * gp["nrmse_port"]); chk("item 6: carrier error / std(x_c), benchmark, %", "0.94", 100 * gg["nrmse_port"])
    chk("item 6: BER, proposed", "4.5e-3", gp["ber_msg"]); chk("item 6: BER, benchmark", "4.5e-3", gg["ber_msg"])

section("Table VI and Fig. 9: reference scenarios")
if CE:
    dot = lambda s: s.replace("·", ".")
    for nome, rows in (("prop", dict(A_txt=".x.8..g.g.f.8|?C.|.", A=["0.519", "0.481", "0.491"], B=["0.000", "0.023"], acq=["0.70", "0.33", "1.33"], fig="0.70")),
                       ("gul", dict(A_txt="..`=re Transmission", A=["0.444", "0.000", "0.047"], B=["0.000", "0.015"], acq=["0.04", "0.01", "0.06"], fig="0.04"))):
        A, B, Q = CE[nome]["A"], CE[nome]["B"], CE[nome]["acq"]
        chk("%s A: decoded text" % nome, rows["A_txt"], dot(A["integra"]["texto"]))
        chk("%s A: BER_trans" % nome, rows["A"][0], A["integra"]["ber_trans"])
        chk("%s A: BER" % nome, rows["A"][1], A["integra"]["ber_reg"])
        chk("%s A: BER (sample-wise)" % nome, rows["A"][2], A["amostra"]["ber_reg"])
        chk("%s B: decoded text" % nome, "Secure Transmission", B["integra"]["texto"])
        chk("%s B: BER" % nome, rows["B"][0], B["integra"]["ber_total"])
        chk("%s B: BER (sample-wise)" % nome, rows["B"][1], B["amostra"]["ber_total"])
        chk("%s B: T_acq of the realization shown in Fig. 9 (median of the 40)" % nome, rows["fig"], B["t_acq"])
        for lab, p, v in zip(("median", "10th pct.", "90th pct."), rows["acq"], (Q["mediana"], Q["p10"], Q["p90"])):
            chk("%s B: T_acq %s over 40 ICs (s)" % (nome, lab), p, v)
    chk("prop A: T_acq (not acquired in 2 s)", "nan", "nan" if CE["prop"]["A"]["t_acq"] is None or np.isnan(CE["prop"]["A"]["t_acq"]) else _fmt(CE["prop"]["A"]["t_acq"]))
    chk("gul A: T_acq (s)", "0.32", CE["gul"]["A"]["t_acq"])
    chk("mean BER over 40 random ICs, proposed", "4.1e-3", CE["prop"]["acq"]["ber_msg"])
    chk("mean BER over 40 random ICs, benchmark", "4.3e-3", CE["gul"]["acq"]["ber_msg"])

section("Table VII, Figs. 10-11: robustness to jamming")
SJ = load_json("jamming", "sjr.json")


def cruzamento(sjrs, ber, alvo):
    """SJR (dB) at which the BER crosses `alvo` (interpolation in log BER), as in the paper."""
    s = np.array(sjrs, float); b = np.maximum(np.array(ber, float), 1e-5)
    o = np.argsort(-s); s = s[o]; b = b[o]
    if b[0] >= alvo:
        return np.inf
    for i in range(len(s) - 1):
        if b[i] < alvo <= b[i + 1]:
            f = (np.log(alvo) - np.log(b[i])) / (np.log(b[i + 1]) - np.log(b[i]))
            return s[i] + f * (s[i + 1] - s[i])
    return -np.inf


if SJ:
    R = SJ["resumo"]
    sel = lambda nome, tipo, alvo, pert=1.0: sorted([r for r in R if r["nome"] == nome and r["tipo"] == tipo and r["alvo"] == alvo
                                                     and r["perturb"] == pert], key=lambda r: -r["sjr"])
    paper = {("gauss", "sinc"): ["22.6", "20.0", "11.2", "9.6"], ("gauss", "port"): ["20.0", "22.3", "10.4", "10.5"],
             ("gauss", "ambos"): ["25.8", "25.3", "15.1", "13.3"], ("tom", "sinc"): [">40", ">40", "37.1", "37.6"],
             ("tom", "port"): [">40", ">40", "34.9", "35.8"], ("tom", "ambos"): [">40", ">40", ">40", ">40"],
             ("pulsado", "sinc"): ["23.5", "21.5", "11.3", "7.4"], ("pulsado", "port"): ["21.1", "25.9", "7.1", "7.8"],
             ("pulsado", "ambos"): ["25.8", "23.9", "13.1", "11.5"]}
    for (tipo, alvo), ps in paper.items():
        vals = []
        for lvl in (1e-2, 1e-1):
            for nome in ("prop", "gul"):
                g = sel(nome, tipo, alvo)
                vals.append(cruzamento([r["sjr"] for r in g], [r["ber"] for r in g], lvl))
        for p, v, lab in zip(ps, vals, ("BER=1e-2 prop", "BER=1e-2 bench", "BER=1e-1 prop", "BER=1e-1 bench")):
            chk("%s/%s: SJR at %s" % (tipo, alvo, lab), p, ">40" if v == np.inf else ("<-10" if v == -np.inf else v))
    port = lambda nome, pert, sjr, tipo="gauss": [r for r in sel(nome, tipo, "sinc", pert) if r["sjr"] == sjr][0]["nrmse_port"]
    chk("attenuation of broadband jamming, proposed (dB)", "24.2", -20 * np.log10(port("prop", 0.0, 20) / 10 ** (-1)))
    chk("attenuation of broadband jamming, benchmark (dB)", "25.5", -20 * np.log10(port("gul", 0.0, 20) / 10 ** (-1)))
    chk("10 Hz tone: gain to the carrier, proposed (dB)", "1.3", 20 * np.log10(port("prop", 1.0, 0, "tom")))
    chk("10 Hz tone: gain to the carrier, benchmark (dB)", "1.7", 20 * np.log10(port("gul", 1.0, 0, "tom")))
    bt = lambda nome, sjr: [r for r in sel(nome, "tom", "sinc") if r["sjr"] == sjr][0]["ber"]
    chk("tone on sync. channel, BER at 30 dB, proposed", "0.28", bt("prop", 30)); chk("tone on sync. channel, BER at 30 dB, benchmark", "0.35", bt("gul", 30))
    note("BER floor (Gaussian, sync. channel, SJR 40 dB; paper: 2-4e-3)", "prop %.1e, bench %.1e" % tuple(
        [r for r in sel(n, "gauss", "sinc") if r["sjr"] == 40][0]["ber"] for n in ("prop", "gul")))
    z = [r["ber"] for n in ("prop", "gul") for r in sel(n, "gauss", "sinc", 0.0) if r["sjr"] >= 30]
    chk("no disturbances: bit errors up to SJR = 30 dB (1596 bits)", "0", float(sum(z)))
    nsim = len(SJ["execucoes"])

BB = load_json("jamming", "ber_bootstrap.json")
if BB:
    R = BB["resumo"]
    chk("Fig. 10: bootstrap/Wilson width, Gaussian and pulsed (median)", "0.9", R["gauss_pulsado"]["mediana"])
    chk("Fig. 10: bootstrap/Wilson width, Gaussian and pulsed (maximum)", "1.5", R["gauss_pulsado"]["maximo"])
    chk("Fig. 10: bootstrap/Wilson width, tone at SJR >= 30 dB (maximum, about 3)", "3", R["tom_sjr_ge_30"]["maximo"], approx=0.05)
else:
    chk("ber_bootstrap.json", "-", None)

section("Table VIII, Fig. 12: confidentiality and key sensitivity")
SG = load_json("jamming", "seguranca.json")
if SG:
    for nome, ps in (("prop", ["0.0041", "0.007", "0.18", "1.89", "0.46", "0.061", "60", "9/10"]),
                     ("gul", ["0.0043", "0.003", "0.12", "1.95", "0.47", "0.051", "60", "5/8"])):
        S = SG[nome]; i = int(np.argmin(S["hp"])); d = SG["deltas"]; i10 = d.index(0.1)
        vals = [CE[nome]["acq"]["ber_msg"], S["kendall"], S["kendall_abs_max"], S["ent_s"], S["direto"], S["hp"][i], float(SG["fcs"][i]),
                "%d/%d" % (sum(v[i10] >= 0.1 for v in S["chave"].values()), len(S["chave"]))]
        for lab, p, v in zip(("legitimate BER (mean of the 40 realizations of Table VI)", "Kendall tau (mean)", "Kendall |tau| (max)", "entropy (bits)", "direct attack BER",
                              "HP attack BER (min)", "HP cutoff (Hz)", "key-effective parameters"), ps, vals):
            chk("%s: %s" % (nome, lab), p, v)
        if nome == "prop":
            chk("prop: the inert parameter", "c", ",".join(p for p, v in S["chave"].items() if v[i10] < 0.1))
    chk("Gaussian entropy maximum (bits)", "2.047", SG["ent_gauss"])
    i1 = SG["deltas"].index(1e-3)
    chk("max BER with 0.1% mismatch, both schemes (<= 8e-3)", "8e-3",
        max(v[i1] for n in ("prop", "gul") for v in SG[n]["chave"].values()), approx=0.07)

section("Table X, Appendix C: calibration of the benchmark")
K = load_json("jamming", "calibracao_gularte.json")
if K:
    chk("chosen interpretation", "dist_fora_u_dentro", K["escolhida"])
    paper = {"10": ["415.0", "1.507", "28.8", "1.82"], "50": ["744.1", "0.680", "24.3", "2.11"],
             "100": ["1398.7", "0.654", "24.5", "2.21"], "200": ["2797.5", "0.647", "24.6", "2.26"]}
    for k, ps in paper.items():
        r = K[K["escolhida"]]["por_k"][k]; r2 = K["dist_dentro_u_dentro"]["por_k"][k]
        for lab, p, v in zip(("max|u|", "RMSE of m_hat", "RMSE, disturbances scaled by F", "E_res"), ps,
                             (r["umax"], r["rmse_m"], r2["rmse_m"], r["eres"])):
            chk("k = %s: %s" % (k, lab), p, v)
    chk("decoded text of the original protocol (scenario A, k = 100)", "..`=re Transmission",
        CE["gul"]["A"]["integra"]["texto"].replace("·", ".") if CE else None)
    n = (sum(len(K[c]["por_k"]) for c in K if c != "escolhida")
         + (sum(len(GA[nm]) * 11 for nm in ("prop", "gul")) if GA else 0) + (nsim if SJ else 0)
         + (4 + sum(len(CE[nm]["acq"]["t"]) for nm in ("prop", "gul")) if CE else 0)
         + (len(SG["pars"]["prop"]) * 30 + len(SG["pars"]["gul"]) * 30 + 24 + 2 if SG else 0))
    chk("simulations in the jamming study (about 3000)", "3000", float(n), approx=0.05)

# =============================================================================
out()
out("Summary: " + ", ".join("%s %d" % kv for kv in sorted(COUNT.items())))
with open(D("paper_values_check.txt"), "w") as fo:
    fo.write("\n".join(LINES) + "\n")
