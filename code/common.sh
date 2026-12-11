# Common settings for the driver scripts (sourced, not executed).
#   PY : Python interpreter        (default: python3)
#   CC : C compiler                (default: gcc)
#   NP : maximum parallel jobs     (default: number of cores)
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-python3}
CC=${CC:-gcc}
NP=${NP:-$(nproc 2>/dev/null || echo 4)}
BIN=$ROOT/build
mkdir -p "$BIN"
export NUMBA_DISABLE_PERFORMANCE_WARNINGS=1 PYTHONWARNINGS=ignore

# compile code/c/<name>.c into build/<name>
compile() { for p in "$@"; do $CC -O3 -o "$BIN/$p" "$ROOT/code/c/$p.c" -lm; done; }

# wait until fewer than NP background jobs are running
throttle() { while [ "$(jobs -rp | wc -l)" -ge "$NP" ]; do sleep 0.1; done; }

# run a Python script and keep its console output in a log file
pylog() { local log=$1; shift; "$PY" "$@" 2>&1 | tee "$log"; }
