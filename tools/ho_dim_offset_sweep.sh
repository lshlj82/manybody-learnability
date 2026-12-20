#!/bin/bash
# Effective dimension, second test: the number of candidate directions fixed (d = 8) and their variance lowered,
# by drawing the planted triples among components offset+1 .. offset+8 (offset 0 is the d = 8 run of
# ho_dim_sweep.sh). Separates "weak" from "many" in N* ~ d^1.1-1.3. Resumable.
#   tmux new -s hooff
#   bash tools/ho_dim_offset_sweep.sh mps 2>&1 | tee log_ho_dim_offset.txt
set -e
DEV=${1:-mps}
STEPS=${STEPS:-20000}
CFG=configs/baselines/cifar10/mlp_cifar10_ho/deg8x24/mlp_bs128_1gpu_layer3_ws_s0.125000_p0.006443_g28_ho_tri_n4_gate.yaml
OUT=docs/data/ho_dim_offset.jsonl
for seed in 1 2; do
  for off in 8 16 24 40 56 88; do
    for N in 2000 5000 10000 20000 45000; do
      if [ -f $OUT ] && grep -q "\"d\": 8, \"k\": 3, \"N\": $N, \"seed\": $seed, \"offset\": $off," $OUT; then continue; fi
      python tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d 8 \
        --pca_offset $off --n_train $N --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV \
        --quiet --result $OUT
    done
  done
done
echo done
