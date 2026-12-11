#!/usr/bin/env bash
# Sections IV-V (A-C) and Appendix B: synchronization theory and simulations.
#   simA_*.txt           gains of Theorem 2, h = 4e-7 (Table III, Fig. 4)
#   simC_eta*.txt        practical gain kappa1 = 500, kappa3 = 1, five noise levels (Table IV, Figs. 6-7)
#   gain_sweep.txt       steady-state errors and control versus kappa1 (Fig. 5a, 5c)
#   random_ic.txt        synchronization from 12 random slave initial conditions (Sec. V-C)
#   cle.txt              largest conditional Lyapunov exponent versus kappa1 (Fig. 5b)
#   theory3.json         constants of Theorems 2-3 (Table III)
#   rigorous_gain.json   sufficient gains with the rigorous box of Theorem 1 (Remark 2)
#   lmi_*.json           polytopic LMI of Theorem 4 (Table III)
# Columns of the simulation files: t, e1, e2, e3, e4, u, x1, x2, x3, x4, y2, eta.
# Run run_absorbing.sh first (rigorous_gain.py reads data/absorbing/regions_best.json).
# Usage: ./run_sync.sh   (under 1 min on 12 cores)
source "$(dirname "$0")/../common.sh"
OUT=$ROOT/data/sync
mkdir -p "$OUT"
compile hg4d cle
cd "$ROOT/code/sync"
H=$BIN/hg4d
# hg4d sync OUT K1 K3 ETA TS T H STRIDE SEED DIST [TON] [NOISE] [ICSEED]
#   ETA: noise bound; TS: hold time of the noise; DIST: scale of the disturbances;
#   TON: time at which the control is switched on; NOISE: 0 uniform held, 1 constant bias eta;
#   ICSEED: random slave initial condition (otherwise y(0) = (-1.5, 4, 20, -3)).

# Theorem 2 gains (kappa1 = 1.2e6, kappa3 = 7600), h = 4e-7, control switched on at t = 1
"$H" sync "$OUT/simA_uniforme.txt" 1.2e6 7600 0.01 1e-3 12 4e-7 1250 1 1.0 1.0 0 > /dev/null &
"$H" sync "$OUT/simA_vies.txt"     1.2e6 7600 0.01 1e-3 12 4e-7 1250 1 1.0 1.0 1 > /dev/null &
"$H" sync "$OUT/simA_semruido.txt" 1.2e6 7600 0.0  1e-3 12 4e-7 1250 1 1.0 1.0 0 > /dev/null &
# practical gain (kappa1 = 500, kappa3 = 1), h = 1e-4
for eta in 0 0.01 0.05 0.1 0.2; do
  throttle; "$H" sync "$OUT/simC_eta${eta}.txt" 500 1 $eta 1e-3 40 1e-4 10 1 1.0 1.0 0 > /dev/null &
done

# Fig. 5a, 5c: same setting as simC_eta0.01 (eta = 0.01, kappa3 = 1) for several kappa1
TMP=$(mktemp -d)
mkdir -p "$TMP/gain" "$TMP/ic" "$TMP/cle"
for K in 15 20 25 30 40 50 60 100 200 400 500 1000 3000 10000; do
  throttle; "$H" sync "$TMP/gain/K1=$K.txt" $K 1 0.01 1e-3 40 1e-4 10 1 1.0 1.0 0 > /dev/null &
done
# Sec. V-C: 12 random slave initial conditions per gain, control active from t = 0
for K in 15 20 30 40 45 50 60 100 200 500 1000 3000 10000; do
  for s in $(seq 1 12); do
    throttle; "$H" sync "$TMP/ic/K1=${K}_seed=$s.txt" $K 1 0.01 1e-3 40 1e-4 100 1 1.0 0.0 0 $s > /dev/null &
  done
done
# Fig. 5b: largest conditional Lyapunov exponent of de/dt = (J(x(t)) - kappa1 B B^T) e, h = 1e-4, T = 400
KCLE="0 5 10 15 20 25 30 35 40 42 44 46 48 50 52 54 56 58 60 65 70 80 90 100 120 150 200 300 500 1000 3000 10000"
for K in $KCLE; do throttle; "$BIN/cle" $K 1e-4 > "$TMP/cle/$K.txt" & done
wait
for K in $KCLE; do cat "$TMP/cle/$K.txt"; done > "$OUT/cle.txt"
"$PY" sweep_summary.py gain "$TMP/gain" "$OUT/gain_sweep.txt"
"$PY" sweep_summary.py ic "$TMP/ic" "$OUT/random_ic.txt"
rm -rf "$TMP"

# theory: Theorems 2-4, Remark 2
pylog "$OUT/theory3_log.txt"       theory3.py
pylog "$OUT/rigorous_gain_log.txt" rigorous_gain.py
pylog "$OUT/lmi_final_log.txt"     lmi_final.py
pylog "$OUT/lmi_refine_log.txt"    lmi_refine.py
pylog "$OUT/lmi_stage1_log.txt"    lmi_stage1.py
echo "sync: done"
