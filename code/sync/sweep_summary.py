"""Summaries of the practical-gain runs of Section V-C (called by run_sync.sh).

  python sweep_summary.py gain  RUNDIR OUT   -> data/sync/gain_sweep.txt  (Fig. 5a, 5c)
  python sweep_summary.py ic    RUNDIR OUT   -> data/sync/random_ic.txt   (text of Sec. V-C)

Each run file is the output of `hg4d sync` (columns: t, e1..e4, u, x1..x4, y2, eta).
Statistics are taken in steady state, t > 20.

gain: one line per gain, "K1=<k> max |e1|..|e4| rms e1..e4 umax <max|u|> urms <rms u>",
      from files K1=<k>.txt (fixed slave initial condition, control on at t = 1).
ic:   files K1=<k>_seed=<s>.txt (random slave initial conditions, control on at t = 0);
      a run counts as synchronized when the RMS of every error component is below 1
      (unsynchronized runs have RMS(e3) of about 60).
"""
import glob, os, re, sys
import numpy as np

T_SS = 20.0


def stats(path):
    A = np.atleast_2d(np.loadtxt(path))
    m = A[:, 0] > T_SS
    if not m.any():                     # run diverged before t = T_SS
        nan = np.full(4, np.nan)
        return nan, nan, np.nan, np.nan
    E, U = A[m, 1:5], A[m, 5]
    return np.abs(E).max(0), np.sqrt((E ** 2).mean(0)), np.abs(U).max(), np.sqrt((U ** 2).mean())


def gain(rundir, out):
    files = glob.glob(os.path.join(rundir, "K1=*.txt"))
    ks = sorted((float(re.search(r"K1=([0-9.e+]+)\.txt", f).group(1)), f) for f in files)
    with open(out, "w") as fo:
        for k, f in ks:
            mx, rms, umax, urms = stats(f)
            fo.write("K1=%g max %s rms %s umax %.4g urms %.4g\n" % (
                k, " ".join("%.4g" % v for v in mx), " ".join("%.4g" % v for v in rms), umax, urms))
    print(open(out).read(), end="")


def ic(rundir, out):
    runs = {}
    for f in glob.glob(os.path.join(rundir, "K1=*_seed=*.txt")):
        mm = re.search(r"K1=([0-9.e+]+)_seed=(\d+)\.txt", f)
        runs.setdefault(float(mm.group(1)), []).append((int(mm.group(2)), f))
    with open(out, "w") as fo:
        fo.write("# kappa1, number of synchronized runs / number of random slave initial conditions,"
                 " then RMS(e1..e4) for t>20 per seed\n")
        for k in sorted(runs):
            lines, nok = [], 0
            for s, f in sorted(runs[k]):
                _, rms, _, _ = stats(f)
                ok = bool(np.all(rms < 1.0)) and bool(np.all(np.isfinite(rms)))
                nok += ok
                lines.append("   seed %2d: %s %s" % (s, " ".join("%.3g" % v for v in rms), "sync" if ok else "NOT sync"))
            fo.write("K1=%g synchronized %d/%d\n" % (k, nok, len(runs[k])) + "\n".join(lines) + "\n")
    print("".join(l for l in open(out) if l.startswith("K1=")), end="")


if __name__ == "__main__":
    {"gain": gain, "ic": ic}[sys.argv[1]](sys.argv[2], sys.argv[3])
