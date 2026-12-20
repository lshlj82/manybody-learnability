#!/bin/bash
# Kuramoto teachers on a machine with two RTX 5090: the three additions the paper's limitations name.
#   (a) larger systems: n = 96 and 128 (142,880 and 341,376 candidate triangles), triadic-only teacher, D = infinity and
#       0.5, around the search's threshold (x = N / (m ln(E/m)) from 1.3 to 7); the oracle and the pairwise MLP too
#   (b) quenched disorder: teacher realizations #1-#4 at n = 32, 48, 64, D = infinity and 0.5, both teachers
#   (c) non-equilibrium sampling: Lorentzian natural frequencies of width gamma = 0.5 at n = 48, D = 1 and 0.5, both
#       teachers (the drift then has a frequency part the students must learn too)
# The search runs on the GPUs (one shard per GPU), the MLP and oracle on the CPU.
#   tmux new -s k3_cpu ; bash tools/kuramoto_sweep3.sh cpu 2>&1 | tee log_kuramoto3_cpu.txt
#   tmux new -s k3_gpu0; bash tools/kuramoto_sweep3.sh gpu0 2>&1 | tee log_kuramoto3_gpu0.txt
#   tmux new -s k3_gpu1; bash tools/kuramoto_sweep3.sh gpu1 2>&1 | tee log_kuramoto3_gpu1.txt
# On a machine with more GPUs the second argument sets the shard (default: GPU index + 1 over 2), and SKIP_BIG=1
# skips stage (a), e.g. four RTX 4090s on another machine taking over stages (b) and (c):
#   SKIP_BIG=1 bash tools/kuramoto_sweep3.sh gpu0 1/4 ... gpu3 4/4  -> checkpoint/kbody/kuramoto3_<host>_gpuK.csv
# Results: checkpoint/kbody/kuramoto3_mlp.csv, kuramoto3_gpu0.csv, kuramoto3_gpu1.csv. Start the CPU job first: it
# simulates and caches the snapshots (n = 128 at N = 4,000 takes a few minutes) that the GPU jobs then reuse.
set -e
cd "$(dirname "$0")/.."
# on a shared machine CPU cores 1 and 3 are left free for other users; every job and its
# workers are pinned to the other cores
CORES="0,2,4-$(( $(nproc) - 1 ))"
PY="taskset -c $CORES python"
MODE=${1:-cpu}
NBIG="500 707 1000 1414 2000 2828 4000"
NSTD="1000 2000 4000 8000 16000 32000"
REAL="kuramoto#1 kuramoto#2 kuramoto#3 kuramoto#4 kuramoto_pairs#1 kuramoto_pairs#2 kuramoto_pairs#3 kuramoto_pairs#4"
if [ "$MODE" = cpu ]; then
  OUT=checkpoint/kbody/kuramoto3_mlp.csv
  $PY tools/kuramoto_sweep.py --students pairwise_x4_long oracle --teachers kuramoto --n 96 128 --D inf 0.5 --N $NBIG \
    --jobs ${JOBS:-8} --out $OUT
  $PY tools/kuramoto_sweep.py --students pairwise_x4_long oracle --teachers $REAL --n 32 48 64 --D inf 0.5 --N $NSTD \
    --jobs ${JOBS:-8} --out $OUT
  $PY tools/kuramoto_sweep.py --students pairwise_x4_long oracle --n 48 --D 1 0.5 --gamma 0.5 --N $NSTD \
    --jobs ${JOBS:-8} --out $OUT
else
  GPU=${MODE#gpu}; SHARD=${2:-$((GPU + 1))/2}
  export CUDA_VISIBLE_DEVICES=$GPU
  if [ -n "$2" ]; then OUT=checkpoint/kbody/kuramoto3_$(hostname -s)_$MODE.csv; else OUT=checkpoint/kbody/kuramoto3_$MODE.csv; fi
  [ -z "$SKIP_BIG" ] && \
  $PY tools/kuramoto_sweep.py --students gated_long_closed_slow --teachers kuramoto --n 96 128 --D inf 0.5 --N $NBIG \
    --device cuda --jobs ${JOBS:-2} --shard $SHARD --out $OUT
  $PY tools/kuramoto_sweep.py --students gated_long_closed_slow --teachers $REAL --n 32 48 64 --D inf 0.5 \
    --N 250 500 1000 2000 4000 --device cuda --jobs ${JOBS:-2} --shard $SHARD --out $OUT
  $PY tools/kuramoto_sweep.py --students gated_long_closed_slow --n 48 --D 1 0.5 --gamma 0.5 --N $NSTD \
    --device cuda --jobs ${JOBS:-2} --shard $SHARD --out $OUT
fi
echo done
