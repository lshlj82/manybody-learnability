#!/bin/bash
# Interaction-order diagnostic on fully trained CIFAR-10 networks (paper, section "Back to CIFAR-10:
# why the pairwise network needs no help"): for each graph, a pairwise network (HO.ORDER 1), the network with three-body terms on triangles (as
# configured), both trained for 200 epochs, and an untrained pairwise network as reference; each probed over the
# 16 image patches and the 64 node groups of layers 1-3. Resumable: finished checkpoints and probes are skipped.
#
#   tmux new -s hocontent
#   bash tools/ho_content_sweep.sh mps 2>&1 | tee log_ho_content.txt
#
# Results: docs/data/ho_content_full.jsonl (+ per-set npz); checkpoints: checkpoint/ho_content/full/.
set -e
DEV=${1:-mps}
EPOCHS=${EPOCHS:-200}
D=configs/baselines/cifar10/mlp_cifar10_ho/deg8x24
GRAPHS="s0.125000_p0.006443_g28 s0.126496_p0.078925_g7 s0.129515_p0.163768_g5 s0.125000_p0.382826_g27"
CK=checkpoint/ho_content/full
OUT=docs/data/ho_content_full.jsonl
mkdir -p $CK
for g in $GRAPHS; do
  cfg=$D/mlp_bs128_1gpu_layer3_ws_${g}_ho_tri_n4_gate.yaml
  tag=${g##*_}                                   # g28, g7, ...
  [ -f $CK/init_$tag.pt ] || python tools/ho_content_cifar.py train --cfg $cfg --order 1 --epochs 0 --out $CK/init_$tag.pt
  [ -f $CK/pw_$tag.pt ]   || python tools/ho_content_cifar.py train --cfg $cfg --order 1 --epochs $EPOCHS --device $DEV --out $CK/pw_$tag.pt
  [ -f $CK/tri_$tag.pt ]  || python tools/ho_content_cifar.py train --cfg $cfg --epochs $EPOCHS --device $DEV --out $CK/tri_$tag.pt
  for net in pw init tri; do
    for blk in patches:0 nodes:1 nodes:2 nodes:3; do
      b=${blk%%:*}; L=${blk##*:}
      key="\"ckpt\": \"${net}_${tag}.pt\", \"test_err\": [0-9.]*, \"blocks\": \"$b\", \"layer\": $L,"
      if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
      python tools/ho_content_cifar.py probe --ckpt $CK/${net}_$tag.pt --blocks $b --layer $L --B 1000 --n_sets 1000 --out $OUT
    done
  done
done
echo done
