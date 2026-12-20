#!/bin/bash
# Effective-dimension test (paper, section "Back to CIFAR-10: why the pairwise network needs no help"):
# planted three-body targets on CIFAR-10 images, products of standardized principal-component scores with the groups
# drawn among the top d components; the pairwise relational MLP of graph 28 regresses them from N images with a fixed
# budget of SGD steps. If the number of candidate directions d plays the role of n for the spin teachers, the
# samples needed grow as a power of d. Resumable: finished (d, N, seed) are skipped.
#
#   tmux new -s hodim
#   bash tools/ho_dim_sweep.sh mps 2>&1 | tee log_ho_dim.txt
set -e
DEV=${1:-mps}
STEPS=${STEPS:-20000}
CFG=configs/baselines/cifar10/mlp_cifar10_ho/deg8x24/mlp_bs128_1gpu_layer3_ws_s0.125000_p0.006443_g28_ho_tri_n4_gate.yaml
OUT=docs/data/ho_dim.jsonl
for seed in 1 2; do
  for d in 8 12 16 24 32 48 64 96; do
    for N in 2000 5000 10000 20000 45000; do
      if [ -f $OUT ] && grep -q "\"d\": $d, \"k\": 3, \"N\": $N, \"seed\": $seed," $OUT; then continue; fi
      python tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d $d \
        --n_train $N --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV --quiet --result $OUT
    done
  done
done
echo done
