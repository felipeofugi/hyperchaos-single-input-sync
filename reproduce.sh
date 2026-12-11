#!/usr/bin/env bash
# Reproduce the data, figures and reported values of the paper.
#
# Usage: ./reproduce.sh [STEP ...]
#   STEP: system | absorbing | sync | jamming | figures | check     (default: all, in this order)
#
# Environment variables:
#   PY        Python interpreter with the packages of requirements.txt (default: python3)
#   NP        maximum number of parallel jobs (default: number of cores)
#   CC        C compiler (default: gcc)
#   WITH_SOS  1 = also run the SOS search of Section III-B (about 6 min more)
#
# Total time: about 8 min on a 12-core desktop (without WITH_SOS).
set -euo pipefail
cd "$(dirname "$0")"
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(system absorbing sync jamming figures check)
for s in "${STEPS[@]}"; do
  start=$SECONDS
  echo "=================== $s"
  case $s in
    system)    bash code/system/run_system.sh ;;
    absorbing) bash code/absorbing/run_absorbing.sh ;;
    sync)      bash code/sync/run_sync.sh ;;
    jamming)   bash code/jamming/run_jamming.sh ;;
    figures)   bash code/figures/make_figures.sh ;;
    check)     "${PY:-python3}" code/check_paper_values.py ;;
    *) echo "unknown step: $s"; exit 1 ;;
  esac
  echo "=================== $s finished in $((SECONDS - start)) s"
done
