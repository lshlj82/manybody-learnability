#!/bin/bash
# The image analyses of the paper repeated on a second data set: ImageNet at 32x32 pixels, 100 classes, 50,000
# training images (tools/prepare_imagenet32.py), with the same network and the same scripts as for CIFAR-10.
# Plan and predictions: docs/imagenet32_plan.md. Three stages, each resumable (finished runs are skipped):
#
#   dim      effective dimension: planted three-body targets among the top d principal components, pixels and
#            whitened inputs (as tools/ho_dim_sweep.sh and ho_dim_white_sweep.sh)        -> docs/data/in32_dim*.jsonl
#   content  interaction order: pairwise and three-body networks trained for 200 epochs on four graphs, and
#            untrained ones, probed over patches and node groups (as ho_content_sweep.sh) -> docs/data/in32_content.jsonl
#   test24   the registered test on 24 graphs (docs/imagenet32_test.md)                 -> docs/data/in32_test24.jsonl
#   null     descriptive check of the null result: pairwise, triangles and random triples on the same four graphs,
#            three training seeds                                                         -> docs/data/in32_null.jsonl
#
#   python tools/prepare_imagenet32.py folders --src <ImageNet> --dst pycls/datasets/data/imagenet32
#   tmux new -s in32a;  bash tools/imagenet32_sweep.sh dim cuda:0 2>&1 | tee log_in32_dim.txt
#   tmux new -s in32b;  bash tools/imagenet32_sweep.sh content cuda:1 2>&1 | tee log_in32_content.txt
#   (then)              bash tools/imagenet32_sweep.sh null cuda:1 2>&1 | tee log_in32_null.txt
#
# CORES: CPU cores to use (default: all but cores 1 and 3, which stay free on the two-GPU server; Linux only).
# TAG:   suffix of the result files and of the checkpoint folder, for a second machine, so that its results do not
#        mix with the first one's:   TAG=_m4max bash tools/imagenet32_sweep.sh dim mps   -> docs/data/in32_dim_m4max.jsonl
set -e
STAGE=${1:?stage: dim, white_small, content, null, test24_prep, test24, width_big, three_big or test24_more}
DEV=${2:-cuda:0}
export CIFAR10_DIR=${IN32_DIR:-pycls/datasets/data/imagenet32}
[ -f $CIFAR10_DIR/stats.json ] || { echo "no data set in $CIFAR10_DIR: run tools/prepare_imagenet32.py first"; exit 1; }
RUN="python"
if command -v taskset >/dev/null; then RUN="taskset -c ${CORES:-0,2,4-$(($(nproc --all) - 1))} python"; fi
TAG=${TAG:-}
PDEV=$DEV; case $DEV in mps*) PDEV=cpu;; esac          # the probes use float64, which mps lacks
THREADS=${THREADS:-8}
STEPS=${STEPS:-20000}
EPOCHS=${EPOCHS:-200}
D=configs/baselines/cifar10/mlp_cifar10_ho/deg8x24
[ -d $D ] || python tools/gen_ho_configs.py deg8x24 --graphs deg8x24 --variants pairwise tri wedge rand --per-node 4 --gate --seeds 4
GRAPHS="s0.125000_p0.006443_g28 s0.126496_p0.078925_g7 s0.129515_p0.163768_g5 s0.125000_p0.382826_g27"
CFG=$D/mlp_bs128_1gpu_layer3_ws_s0.125000_p0.006443_g28_ho_tri_n4_gate.yaml
CK=checkpoint/ho_content/in32$TAG
mkdir -p $CK docs/data

if [ $STAGE = dim ]; then
  OUT=docs/data/in32_dim$TAG.jsonl
  for seed in 1 2; do for d in 8 12 16 24 32; do for N in 2000 5000 10000 20000 45000; do
    if [ -f $OUT ] && grep -q "\"d\": $d, \"k\": 3, \"N\": $N, \"seed\": $seed," $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d $d --n_train $N \
      --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
  OUT=docs/data/in32_dim_white$TAG.jsonl
  for seed in 1 2; do for d in 8 16 32 64; do for N in 2000 5000 10000 20000 45000; do
    if [ -f $OUT ] && grep -q "\"d\": $d, \"k\": 3, \"N\": $N, \"seed\": $seed, \"offset\": 0, \"whiten\": $d," $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d $d --whiten $d \
      --n_train $N --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = white_small ]; then
  # added after the dim stage (docs/imagenet32_plan.md, amendment 1): smaller N for the whitened inputs at d = 8, 16,
  # as in the CIFAR-10 sweep, so that the threshold is resolved at d = 8
  OUT=docs/data/in32_dim_white$TAG.jsonl
  for seed in 1 2; do for d in 8 16; do for N in 500 1000; do
    if [ -f $OUT ] && grep -q "\"d\": $d, \"k\": 3, \"N\": $N, \"seed\": $seed, \"offset\": 0, \"whiten\": $d," $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $CFG --order 1 --planted 3 --features pca --pca_d $d --whiten $d \
      --n_train $N --steps $STEPS --lr 0.01 --seed $seed --target_seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = content ]; then
  OUT=docs/data/in32_content$TAG.jsonl
  for g in $GRAPHS; do
    cfg=$D/mlp_bs128_1gpu_layer3_ws_${g}_ho_tri_n4_gate.yaml
    tag=${g##*_}
    [ -f $CK/init_$tag.pt ] || $RUN tools/ho_content_cifar.py train --cfg $cfg --order 1 --epochs 0 --threads $THREADS --out $CK/init_$tag.pt
    [ -f $CK/pw_$tag.pt ]   || $RUN tools/ho_content_cifar.py train --cfg $cfg --order 1 --epochs $EPOCHS --device $DEV --threads $THREADS --quiet --out $CK/pw_$tag.pt
    [ -f $CK/tri_$tag.pt ]  || $RUN tools/ho_content_cifar.py train --cfg $cfg --epochs $EPOCHS --device $DEV --threads $THREADS --quiet --out $CK/tri_$tag.pt
    for net in pw init tri; do for blk in patches:0 nodes:1 nodes:2 nodes:3; do
      b=${blk%%:*}; L=${blk##*:}
      key="\"ckpt\": \"${net}_${tag}.pt\", \"test_err\": [0-9.]*, \"blocks\": \"$b\", \"layer\": $L,"
      if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
      $RUN tools/ho_content_cifar.py probe --ckpt $CK/${net}_$tag.pt --blocks $b --layer $L --B 1000 --n_sets 1000 --threads $THREADS --device $PDEV --out $OUT
    done; done
  done
elif [ $STAGE = test24 ]; then
  # registered test (docs/imagenet32_test.md): 24 graphs, seeds 4-6, four variants: pairwise (FLOPs-matched), triangles,
  # random triples, and a pairwise network of the three-body networks' width (1155). SHARD=i/n (default 0/1) takes
  # every n-th run starting at the i-th, so that several copies can share the work:
  #   bash tools/imagenet32_sweep.sh test24_prep                       (once: writes the configurations)
  #   SHARD=0/4 bash tools/imagenet32_sweep.sh test24 cuda:0  ...  SHARD=3/4 bash tools/imagenet32_sweep.sh test24 cuda:1
  OUT=docs/data/in32_test24$TAG.jsonl
  NARROW=configs/baselines/cifar10/mlp_cifar10_ho/narrow_in32
  [ -d $NARROW ] || { echo "run first: bash tools/imagenet32_sweep.sh test24_prep"; exit 1; }
  SI=${SHARD%%/*}; SN=${SHARD##*/}; SI=${SI:-0}; SN=${SN:-1}
  i=0
  for seed in 4 5 6; do for tri in $D/*_ho_tri_n4_gate.yaml; do for v in pairwise tri rand narrow; do
    i=$((i + 1)); [ $(((i + (i - 1) / 4) % SN)) -eq $SI ] || continue     # shifted per graph: every copy gets all variants
    case $v in
      pairwise) cfg=$tri; extra="--order 1"; okey=1;;
      tri)      cfg=$tri; extra=""; okey=2;;
      rand)     cfg=${tri/_ho_tri_/_ho_rand_}; extra=""; okey=2;;
      narrow)   cfg=$NARROW/$(basename ${tri/_ho_tri_n4_gate/_ho_pairwise_w1155}); extra=""; okey=1;;
    esac
    [ -f $cfg ] || { echo "missing $cfg"; exit 1; }
    key="\"cfg\": \"$(basename $cfg)\", \"order\": $okey, \"seed\": $seed,"
    if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $cfg $extra --epochs $EPOCHS --seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = width_big ]; then
  # follow-up (docs/imagenet32_width.md): does the gain of the narrow pairwise network shrink with more images per
  # class? The 24 graphs, seeds 4 and 5, the FLOPs-matched and the narrow pairwise network, on the larger data set:
  #   IN32_DIR=pycls/datasets/data/imagenet32_big SHARD=0/2 bash tools/imagenet32_sweep.sh width_big mps    (and 1/2)
  OUT=docs/data/in32_width_big$TAG.jsonl
  NARROW=configs/baselines/cifar10/mlp_cifar10_ho/narrow_in32
  [ -d $NARROW ] || python tools/gen_ho_configs.py narrow_in32 --graphs deg8x24 --variants pairwise --width 1155 --seeds 3
  SI=${SHARD%%/*}; SN=${SHARD##*/}; SI=${SI:-0}; SN=${SN:-1}
  i=0
  for seed in 4 5; do for tri in $D/*_ho_tri_n4_gate.yaml; do for v in pairwise narrow; do
    i=$((i + 1)); [ $(((i + (i - 1) / 2) % SN)) -eq $SI ] || continue
    if [ $v = pairwise ]; then cfg=$tri; extra="--order 1"; else cfg=$NARROW/$(basename ${tri/_ho_tri_n4_gate/_ho_pairwise_w1155}); extra=""; fi
    key="\"cfg\": \"$(basename $cfg)\", \"order\": 1, \"seed\": $seed,"
    if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $cfg $extra --epochs $EPOCHS --seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = three_big ]; then
  # registered test on the larger data set (docs/imagenet32_three.md): the 24 graphs, seeds 4-6, triangles and random
  # triples; and the two pairwise networks for seed 6 (their seeds 4 and 5 are the width_big runs of the same machine):
  #   IN32_DIR=pycls/datasets/data/imagenet32_big TAG=_node26 SHARD=0/4 bash tools/imagenet32_sweep.sh three_big cuda:0
  OUT=docs/data/in32_three_big$TAG.jsonl
  NARROW=configs/baselines/cifar10/mlp_cifar10_ho/narrow_in32
  [ -d $NARROW ] || python tools/gen_ho_configs.py narrow_in32 --graphs deg8x24 --variants pairwise --width 1155 --seeds 3
  SI=${SHARD%%/*}; SN=${SHARD##*/}; SI=${SI:-0}; SN=${SN:-1}
  i=0
  for seed in 4 5 6; do for tri in $D/*_ho_tri_n4_gate.yaml; do for v in tri rand pairwise narrow; do
    i=$((i + 1)); [ $(((i + (i - 1) / 4) % SN)) -eq $SI ] || continue
    case $v in
      pairwise) cfg=$tri; extra="--order 1"; okey=1;;
      tri)      cfg=$tri; extra=""; okey=2;;
      rand)     cfg=${tri/_ho_tri_/_ho_rand_}; extra=""; okey=2;;
      narrow)   cfg=$NARROW/$(basename ${tri/_ho_tri_n4_gate/_ho_pairwise_w1155}); extra=""; okey=1;;
    esac
    if [ $okey = 1 ] && [ $seed != 6 ]; then continue; fi
    [ -f $cfg ] || { echo "missing $cfg"; exit 1; }
    key="\"cfg\": \"$(basename $cfg)\", \"order\": $okey, \"seed\": $seed,"
    if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $cfg $extra --epochs $EPOCHS --seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = test24_more ]; then
  # more seeds for the contrast W of the registered test (docs/imagenet32_more.md): the 24 graphs, triangles, random
  # triples and the narrow pairwise network, on the smaller set; SEEDS (default "7 8") are the training seeds:
  #   TAG=_node1 SEEDS="7 8" SHARD=0/4 bash tools/imagenet32_sweep.sh test24_more cuda:0
  OUT=docs/data/in32_test24_more$TAG.jsonl
  NARROW=configs/baselines/cifar10/mlp_cifar10_ho/narrow_in32
  [ -d $NARROW ] || python tools/gen_ho_configs.py narrow_in32 --graphs deg8x24 --variants pairwise --width 1155 --seeds 3
  SI=${SHARD%%/*}; SN=${SHARD##*/}; SI=${SI:-0}; SN=${SN:-1}
  i=0
  for seed in ${SEEDS:-7 8}; do for tri in $D/*_ho_tri_n4_gate.yaml; do for v in tri rand narrow; do
    i=$((i + 1)); [ $((i % SN)) -eq $SI ] || continue        # three variants: use 2 or 4 copies
    case $v in
      tri)      cfg=$tri; extra=""; okey=2;;
      rand)     cfg=${tri/_ho_tri_/_ho_rand_}; extra=""; okey=2;;
      narrow)   cfg=$NARROW/$(basename ${tri/_ho_tri_n4_gate/_ho_pairwise_w1155}); extra=""; okey=1;;
    esac
    [ -f $cfg ] || { echo "missing $cfg"; exit 1; }
    key="\"cfg\": \"$(basename $cfg)\", \"order\": $okey, \"seed\": $seed,"
    if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $cfg $extra --epochs $EPOCHS --seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
elif [ $STAGE = test24_prep ]; then
  python tools/gen_ho_configs.py narrow_in32 --graphs deg8x24 --variants pairwise --width 1155 --seeds 3
  ls $D/*_ho_tri_n4_gate.yaml | wc -l
elif [ $STAGE = null ]; then
  OUT=docs/data/in32_null$TAG.jsonl
  for seed in 1 2 3; do for g in $GRAPHS; do for v in pairwise tri rand; do
    cfg=$D/mlp_bs128_1gpu_layer3_ws_${g}_ho_${v/pairwise/tri}_n4_gate.yaml
    order=$([ $v = pairwise ] && echo "--order 1" || echo "")
    okey=$([ $v = pairwise ] && echo 1 || echo 2)
    key="\"cfg\": \"$(basename $cfg)\", \"order\": $okey, \"seed\": $seed,"
    if [ -f $OUT ] && grep -q "$key" $OUT; then continue; fi
    $RUN tools/ho_content_cifar.py train --cfg $cfg $order --epochs $EPOCHS --seed $seed --device $DEV --threads $THREADS --quiet --result $OUT
  done; done; done
else
  echo "unknown stage $STAGE"; exit 1
fi
echo done
