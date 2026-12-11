#!/usr/bin/env bash
# Section III and Appendix A: absorbing set of the disturbed master (Theorem 1).
#   symcheck.py        symbolic check of the identities for dV_A/dt and dV_B/dt (Step 1)
#   const.py           maxima of the quadratic and cubic forms on the unit sphere (Step 2)
#   sos_mh3.py         SOS certificate of |C| <= 18 for the cubic form (Step 2)
#   regions.py         bounds of Steps 3-5, choice of (sigma, s*, c_E), constants of Theorem 1
#   samplecheck.py     4e5 random states with E >= E*: D+V/E (Remark 1)
#   threshold.py       sampled max of dV/dt / E for E = 1e3 ... 1e6 (Remark 1)
#   prop2_verifica.py  symbolic verification of the proof of Proposition 2
# Optional (WITH_SOS=1): SOS search of Section III-B at weighted degrees 4, 6 and 8
# (run_margin.py + sos_w.py), about 6 min; degree 8 needs about 1.5 GB of memory.
# Output: data/absorbing/*.json and *_log.txt
# Usage: ./run_absorbing.sh            (about 2.5 min)
#        WITH_SOS=1 ./run_absorbing.sh
source "$(dirname "$0")/../common.sh"
OUT=$ROOT/data/absorbing
mkdir -p "$OUT"
cd "$ROOT/code/absorbing"

pylog "$OUT/symcheck_log.txt"    symcheck.py
pylog "$OUT/const_log.txt"       const.py
pylog "$OUT/sos_mh3_log.txt"     sos_mh3.py
pylog "$OUT/regions_log.txt"     regions.py
pylog "$OUT/samplecheck_log.txt" samplecheck.py
pylog "$OUT/threshold_log.txt"   threshold.py
pylog "$OUT/prop2_log.txt"       prop2_verifica.py
if [ "${WITH_SOS:-0}" = "1" ]; then
  for D in 4 6 8; do
    SOS_D=$D "$PY" run_margin.py 2>&1 | tee "$OUT/sos_margins_D$D.txt"
  done
fi
echo "absorbing: done"
