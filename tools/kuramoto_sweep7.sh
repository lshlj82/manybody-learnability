#!/bin/bash
# Larger systems on the oscillator teachers (cost_all and the oscillator table of the manuscript), in three stages:
#   units   units on the true triangles at n = 96 ... 384 below the 500 snapshots where the earlier sweeps start
#           (their threshold is near 40 snapshots at n <= 64), uniform phases and the ordered state; CPU, minutes
#   mlp     the pairwise MLP at n = 96, 128, 192 up to the 32,000 snapshots it has at n <= 64 (4,000 so far); CPU
#   pairs   the gated search on the teacher with an additional pairwise coupling, ordered state, at n = 96 and 128
#           (n <= 64 so far): does its raised threshold persist?  Hours; DEVICE=mps (Apple GPU) or cuda
#   bash tools/kuramoto_sweep7.sh units && bash tools/kuramoto_sweep7.sh mlp      -> checkpoint/kbody/kuramoto7_cpu.csv
#   DEVICE=mps JOBS=2 bash tools/kuramoto_sweep7.sh pairs                         -> checkpoint/kbody/kuramoto7_pairs.csv
set -e
cd "$(dirname "$0")/.."
MODE=${1:-units}
if [ "$MODE" = units ]; then
  python tools/kuramoto_sweep.py --teachers kuramoto --students oracle --n 96 128 192 256 384 --D inf 0.5 \
    --N 30 60 125 250 --jobs ${JOBS:-12} --out checkpoint/kbody/kuramoto7_cpu.csv
  python tools/kuramoto_sweep.py --teachers kuramoto --students oracle --n 192 256 384 --D inf 0.5 \
    --N 500 1000 --jobs ${JOBS:-12} --out checkpoint/kbody/kuramoto7_cpu.csv
elif [ "$MODE" = mlp ]; then
  python tools/kuramoto_sweep.py --teachers kuramoto --students pairwise_x4_long --n 96 128 192 --D inf 0.5 \
    --N 8000 16000 32000 --jobs ${JOBS:-12} --out checkpoint/kbody/kuramoto7_cpu.csv
else
  python tools/kuramoto_sweep.py --teachers kuramoto_pairs --students gated_long_closed_slow --n 96 --D 0.5 \
    --N 2000 4000 8000 16000 32000 --device ${DEVICE:-cpu} --jobs ${JOBS:-2} --out checkpoint/kbody/kuramoto7_pairs.csv
  python tools/kuramoto_sweep.py --teachers kuramoto_pairs --students gated_long_closed_slow --n 128 --D 0.5 \
    --N 4000 8000 16000 32000 --device ${DEVICE:-cpu} --jobs ${JOBS:-2} --out checkpoint/kbody/kuramoto7_pairs.csv
fi
echo done
