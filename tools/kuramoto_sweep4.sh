#!/bin/bash
# Oscillator search at n = 192 (m = 96 hidden triangles, 1,161,280 candidates): the threshold's scaling
# N* ~ m ln(E/m) tested one more octave in n and a decade in E. Triadic-only teacher, D = infinity, N at
# x = N / (m ln(E/m)) = 2.5, 3.5, 5, 7 (m ln(E/m) = 902). On the Mac (128 GB unified memory), one run at a time:
#   tmux new -s k4; bash tools/kuramoto_sweep4.sh mps 2>&1 | tee log_kuramoto4.txt      -> checkpoint/kbody/kuramoto4.csv
# or on the two-GPU machine (two RTX 5090; CPU cores 1 and 3 left free), one shard per GPU, two runs each:
#   tmux new -s k4_gpu0; bash tools/kuramoto_sweep4.sh gpu0 2>&1 | tee log_kuramoto4_gpu0.txt
#   tmux new -s k4_gpu1; bash tools/kuramoto_sweep4.sh gpu1 2>&1 | tee log_kuramoto4_gpu1.txt   -> kuramoto4_gpu<K>.csv
# Split between the Mac and the two-GPU machine (the Mac takes the two smaller sizes, the two-GPU machine one of the larger ones per GPU):
#   N="4500 6300" bash tools/kuramoto_sweep4.sh gpu0 ...   N="4500 6300" bash tools/kuramoto_sweep4.sh gpu1 ...
# The snapshots (N = 6,300 from 64 chains) are simulated by the first job that needs them and cached (a few minutes);
# then several hours per run (n = 128 took 85 minutes with two runs sharing a GPU, and 3.4 times more candidates here).
set -e
cd "$(dirname "$0")/.."
MODE=${1:-mps}
N=${N:-"2250 3150 4500 6300"}      # override to split the sizes between machines, e.g. N="4500 6300" on the two-GPU machine
SHARDS=${SHARDS:-2}
if [ "$MODE" = mps ]; then
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --teachers kuramoto --n 192 --D inf --N $N \
    --device mps --jobs 1 --out checkpoint/kbody/kuramoto4.csv
else
  # on a shared machine CPU cores 1 and 3 are left free for other users
  CORES="0,2,4-$(( $(nproc) - 1 ))"
  GPU=${MODE#gpu}; SHARD=${2:-$((GPU + 1))/$SHARDS}
  export CUDA_VISIBLE_DEVICES=$GPU
  taskset -c $CORES python tools/kuramoto_sweep.py --students gated_long_closed_slow --teachers kuramoto --n 192 \
    --D inf --N $N --device cuda --jobs 1 --shard $SHARD --out checkpoint/kbody/kuramoto4_$MODE.csv
fi
echo done
