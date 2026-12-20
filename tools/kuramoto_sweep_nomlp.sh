#!/bin/bash
# The oscillator search without its MLP (kbody.kuramoto STUDENTS['gated_long_closed_slow_nomlp']): both teachers,
# D = infinity and 0.5, n = 32, 48, 64, N around the thresholds. For the Mac (mps) or a CUDA machine.
#   tmux new -s knomlp; bash tools/kuramoto_sweep_nomlp.sh mps 2>&1 | tee log_kuramoto_nomlp.txt
set -e
cd "$(dirname "$0")/.."
python tools/kuramoto_sweep.py --students gated_long_closed_slow_nomlp --D inf 0.5 --N 125 250 500 1000 2000 4000 \
  --device ${1:-mps} --jobs ${JOBS:-2} --out checkpoint/kbody/kuramoto_nomlp.csv
echo done
