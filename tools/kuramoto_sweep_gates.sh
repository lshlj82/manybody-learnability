#!/bin/bash
# The oscillator search with its gate trajectories recorded (KBODY_SAVE_OPEN), for the race model of the manuscript on a
# dynamical teacher: n = 64, both teachers, D = infinity and 0.5, N around the thresholds; with and without the MLP.
# Every run writes checkpoint/kbody/kuramoto_gates/<teacher>_<student>_n64_D<D>_N<N>_s0.npz (open gates per overlap
# class every 200 steps, the MLP's absorption of the triadic terms, the final open set).
#   Mac, both stages:        tmux new -s kgates; bash tools/kuramoto_sweep_gates.sh mps 2>&1 | tee log_kuramoto_gates.txt
#   Mac, one stage:          bash tools/kuramoto_sweep_gates.sh mps mlp     |  ... mps nomlp
#   the two-GPU machine (two RTX 5090; CPU cores 1 and 3 left free), one stage per GPU shard, e.g. the no-MLP stage:
#     tmux new -s kg0; bash tools/kuramoto_sweep_gates.sh gpu0 nomlp 2>&1 | tee log_kuramoto_gates_gpu0.txt
#     tmux new -s kg1; bash tools/kuramoto_sweep_gates.sh gpu1 nomlp 2>&1 | tee log_kuramoto_gates_gpu1.txt
#   -> checkpoint/kbody/kuramoto_gates_<mode>.csv on the two-GPU machine; copy the csv files and the npz folder to the Mac afterwards.
set -e
cd "$(dirname "$0")/.."
export KBODY_SAVE_OPEN=checkpoint/kbody/kuramoto_gates
MODE=${1:-mps}; STAGE=${2:-both}
if [ "$MODE" = mps ]; then
  PY=python; DEV=mps; OUT=checkpoint/kbody/kuramoto_gates.csv; SHARD=""
else
  CORES="0,2,4-$(( $(nproc) - 1 ))"; PY="taskset -c $CORES python"; DEV=cuda
  GPU=${MODE#gpu}; export CUDA_VISIBLE_DEVICES=$GPU
  OUT=checkpoint/kbody/kuramoto_gates_$MODE.csv; SHARD="--shard $((GPU + 1))/2"
fi
if [ "$STAGE" = both ] || [ "$STAGE" = mlp ]; then
  $PY tools/kuramoto_sweep.py --students gated_long_closed_slow --n 64 --D inf 0.5 --N 250 500 1000 2000 4000 8000 \
    --device $DEV --jobs ${JOBS:-2} $SHARD --out $OUT
fi
if [ "$STAGE" = both ] || [ "$STAGE" = nomlp ]; then
  $PY tools/kuramoto_sweep.py --students gated_long_closed_slow_nomlp --n 64 --D inf 0.5 --N 250 500 1000 2000 4000 \
    --device $DEV --jobs ${JOBS:-2} $SHARD --out $OUT
fi
echo done
