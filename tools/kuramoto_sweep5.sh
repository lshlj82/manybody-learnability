#!/bin/bash
# Two robustness checks of the oscillator results, for a machine with one RTX 3080 in a couple of hours:
#   (a) a noise strength between the two the paper has, D = 0.7, at n = 64 on both teachers: does the simplicial
#       teacher's threshold rise continuously with the force correlation (3-5 at D = inf and 1, 10-40 at D = 0.5),
#       and the pairwise student's proxy success with it?  Search on the GPU, MLP and oracle on the CPU.
#   (b) a wider frequency dispersion, gamma = 1 at n = 48, D = 1 and 0.5, both teachers (the paper has gamma = 0.5).
#   tmux new -s k5_cpu; bash tools/kuramoto_sweep5.sh cpu 2>&1 | tee log_kuramoto5_cpu.txt   -> checkpoint/kbody/kuramoto5_mlp.csv
#   tmux new -s k5_gpu; bash tools/kuramoto_sweep5.sh gpu 2>&1 | tee log_kuramoto5_gpu.txt   -> checkpoint/kbody/kuramoto5_gated.csv
# Start the CPU job first: it simulates and caches the snapshots the GPU job reuses. SKIP_GAMMA=1 skips stage (b).
set -e
cd "$(dirname "$0")/.."
MODE=${1:-cpu}
if [ "$MODE" = cpu ]; then
  OUT=checkpoint/kbody/kuramoto5_mlp.csv
  python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --n 64 --D 0.7 --N 1000 2000 4000 8000 16000 32000 \
    --jobs ${JOBS:-8} --out $OUT
  [ -z "$SKIP_GAMMA" ] && python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --n 48 --D 1 0.5 --gamma 1.0 \
    --N 1000 2000 4000 8000 16000 32000 --jobs ${JOBS:-8} --out $OUT
else
  OUT=checkpoint/kbody/kuramoto5_gated.csv
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --n 64 --D 0.7 --N 500 1000 2000 4000 8000 \
    --device cuda --jobs ${JOBS:-2} --out $OUT
  [ -z "$SKIP_GAMMA" ] && python tools/kuramoto_sweep.py --students gated_long_closed_slow --n 48 --D 1 0.5 --gamma 1.0 \
    --N 1000 2000 4000 8000 --device cuda --jobs ${JOBS:-2} --out $OUT
fi
echo done
