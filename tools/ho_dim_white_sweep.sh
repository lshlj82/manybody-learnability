#!/bin/bash
# Effective dimension, third test: whitened inputs. The network sees only the top d principal components of the
# images, each scaled to unit variance (train --whiten d), so there are exactly d candidate directions of equal
# variance and the planted triples are among them: the number of candidates varied at equal variance. (The first
# version of this sweep fed 256 whitened components at every d, rows with "whiten": 256 in the output: 256 equal
# candidates, where even the d = 8 target is not learned.) For a CUDA machine.
#   tmux new -s howhite
#   bash tools/ho_dim_white_sweep.sh cuda 2>&1 | tee log_ho_dim_white.txt
set -e
DEV=${1:-cuda}
STEPS=${STEPS:-20000}
CFG=configs/baselines/cifar10/mlp_cifar10_ho/deg8x24/mlp_bs128_1gpu_layer3_ws_s0.125000_p0.006443_g28_ho_tri_n4_gate.yaml
OUT=docs/data/ho_dim_white.jsonl
for seed in 1 2; do
  for d in 8 16 32 64 128 256; do
    for N in 2000 5000 10000 20000 45000; do
      if [ -f $OUT ] && grep -q "\"d\": $d, \"k\": 3, \"N\": $N, \"seed\": $seed, \"offset\": 0, \"whiten\": $d," $OUT; then continue; fi
      python tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d $d \
        --whiten $d --n_train $N --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV \
        --quiet --result $OUT
    done
  done
done
echo done
