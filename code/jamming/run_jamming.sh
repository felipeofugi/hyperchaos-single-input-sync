#!/usr/bin/env bash
# Section V-D and Appendix C: secure communication under jamming, proposed scheme
# versus the benchmark of Gularte et al. (Nonlinear Dyn., 2026), reimplemented.
#   calibra_gularte.py  calibration of the benchmark against Table 3 of its paper (Table X)
#   escala.py           Lyapunov spectra, D_KY, f90 bands and time scaling F (Table V)
#   exp_ganho.py        gain sensitivity of both schemes (choice of kappa1 = 500, Sec. V-D item 6)
#   exp_sjr.py          Monte Carlo BER versus SJR (Figs. 10-11, Table VII)
#   exp_cenario.py      scenarios A and B and acquisition times (Table VI, Fig. 9)
#   exp_seguranca.py    confidentiality, filtering attack, key sensitivity (Table VIII, Fig. 12)
# Output: data/jamming/*.json, cenario_series.npz and *_log.txt
# Usage: ./run_jamming.sh   (about 3 min on 12 cores)
source "$(dirname "$0")/../common.sh"
OUT=$ROOT/data/jamming
mkdir -p "$OUT"
cd "$ROOT/code/jamming"
for s in calibra_gularte escala exp_ganho exp_sjr exp_cenario exp_seguranca; do
  echo "== $s"
  pylog "$OUT/${s}_log.txt" "$s.py"
done
echo "jamming: done"
