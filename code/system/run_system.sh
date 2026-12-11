#!/usr/bin/env bash
# Section II and Table II: data on the proposed system and on the base system.
#   data/system/traj.txt               trajectory on the attractor (Fig. 1)
#   data/system/bif_r.txt, ly_r.txt    bifurcation diagram and exponents versus r (Fig. 3)
#   data/system/lyap_longo.json        Lyapunov spectrum, T = 1e4, three ICs (Eq. (5), Fig. 2)
#   data/system/equilibria.json        equilibria and Jacobian eigenvalues (Table I)
#   data/system/base_lyapunov.txt      Lyapunov spectrum of the base system (Sec. II-A)
#   data/system/screen50.txt           exponents of the systems of Singh & Roy (2018) (Sec. II-A)
#   data/system/master_box_runs.txt    36 long runs of the disturbed master (Table II, rows 2-3)
#   data/system/multistability.json    40 random ICs for (k, d) = (3.5, 1.25) (Sec. II-C)
# Usage: ./run_system.sh   (about 1 min on 12 cores)
source "$(dirname "$0")/../common.sh"
OUT=$ROOT/data/system
mkdir -p "$OUT"
compile hg4d screen50 mbound
cd "$ROOT/code/system"

# Fig. 1: 100 time units after a transient of 200, RK4 with h = 2.5e-4, every 4th step saved
"$BIN/hg4d" traj 3.7 22 -10 1.3 200 100 2.5e-4 4 "$OUT/traj.txt" &
# Fig. 3: r in [5, 34.9], 300 values, continuation of initial conditions (h = 5e-4,
# transient 150, local maxima of x2 and exponents over the next 250 time units)
"$BIN/hg4d" bif 3.7 -10 1.3 5 34.9 300 "$OUT/bif_r.txt" "$OUT/ly_r.txt" > /dev/null &
# Sec. II-A: base system (system 36), same method as Eq. (5): h = 2.5e-4, transient 200, T = 1e4
( for ic in "0.1 0.2 0.3" "-1 3 50" "0.5 -2 12"; do
    printf "IC=(%s) " "$ic"; "$BIN/screen50" 36 2.5e-4 200 10000 $ic
  done > "$OUT/base_lyapunov.txt" ) &
# Sec. II-A: the chaotic systems of Singh & Roy (2018) as printed in their Tables 4-6
# (systems 14 and 44 are not implemented; 51 is an extra variant), h = 1e-3, transient 100, T = 500
( for id in 1 2 3 4 5 6 7 8 9 10 11 12 13 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 \
            31 32 33 34 35 36 37 38 39 40 41 42 43 45 46 47 48 49 50 51; do
    "$BIN/screen50" $id 1e-3 100 500 0.1 0.2 0.3
  done > "$OUT/screen50.txt" ) &
# Table II: 36 runs of 2000 time units from random initial conditions,
# seeds 1-24 with random-phase disturbances and seeds 101-112 without disturbances
TMP=$(mktemp -d)
for s in $(seq 1 24); do throttle; "$BIN/mbound" "$s" 1 > "$TMP/$s.txt" & done
for s in $(seq 101 112); do throttle; "$BIN/mbound" "$s" 0 > "$TMP/$s.txt" & done
wait
for s in $(seq 1 24) $(seq 101 112); do cat "$TMP/$s.txt"; done > "$OUT/master_box_runs.txt"
rm -rf "$TMP"

pylog "$OUT/equilibria_log.txt" equilibria.py
pylog "$OUT/lyap_longo_log.txt" lyap_longo.py
pylog "$OUT/multistability_log.txt" multistability.py
echo "system: done"
