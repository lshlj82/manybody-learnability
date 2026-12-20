#!/bin/bash
# Larger systems on the lab nodes (NVIDIA GPUs), one stage per node; each GPU gets half of the runs (--shard).
#   node2 (2 x RTX 3090)   spin teacher: the gated search at n = 192 and 256 with four times the training steps
#                          (kbody_sweep.py --big_search4)            -> checkpoint/kbody/big_search4_{a,b}.csv
#   node1 (2 x RTX 3090)   oscillators, triadic-only teacher: the gated search at n = 256 (2,763,520 candidate
#                          triangles), uniform phases and ordered state -> checkpoint/kbody/kuramoto8_{a,b}.csv
#   node0 (RTX 3080)       oscillators, teacher with a pairwise coupling, ordered state: the gated search at n = 192
#                                                                    -> checkpoint/kbody/kuramoto8_pairs.csv
#   tmux new -s nodes; bash tools/nodes_sweep.sh node2 2>&1 | tee log_nodes.txt
# Finished runs are kept and skipped when the command is repeated. JOBS: parallel runs per GPU (default 1).
set -e
cd "$(dirname "$0")/.."
J=${JOBS:-1}
case "$1" in
node2)
  CUDA_VISIBLE_DEVICES=0 python tools/kbody_sweep.py --big_search4 --device cuda --jobs $J --shard 1/2 \
    --out checkpoint/kbody/big_search4_a.csv &
  CUDA_VISIBLE_DEVICES=1 python tools/kbody_sweep.py --big_search4 --device cuda --jobs $J --shard 2/2 \
    --out checkpoint/kbody/big_search4_b.csv &
  wait ;;
node1)
  for g in 0 1; do
    CUDA_VISIBLE_DEVICES=$g python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow \
      --n 256 --D inf 0.5 --N 5657 8000 11314 16000 --device cuda --jobs $J --shard $((g + 1))/2 \
      --out checkpoint/kbody/kuramoto8_$([ $g = 0 ] && echo a || echo b).csv &
  done
  wait ;;
node0)
  python tools/kuramoto_sweep.py --teachers kuramoto_pairs --students gated_long_closed_slow --n 192 --D 0.5 \
    --N 8000 16000 32000 --device cuda --jobs $J --out checkpoint/kbody/kuramoto8_pairs.csv ;;
x4a)   # four times the training steps, n = 256, at the sample size just below each threshold (two GPUs, days)
  CUDA_VISIBLE_DEVICES=0 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 256 --D inf --N 8000 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_a0.csv &
  CUDA_VISIBLE_DEVICES=1 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 256 --D 0.5 --N 11314 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_a1.csv &
  wait ;;
x4b)   # the same at n = 192, uniform phases, at the two sample sizes below its threshold (two GPUs, about a day),
       # then one size lower at n = 256
  CUDA_VISIBLE_DEVICES=0 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 192 --D inf --N 4500 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_b0.csv &
  CUDA_VISIBLE_DEVICES=1 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 192 --D inf --N 3150 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_b1.csv &
  wait
  CUDA_VISIBLE_DEVICES=0 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 256 --D inf --N 5657 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_b0.csv &
  CUDA_VISIBLE_DEVICES=1 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 256 --D 0.5 --N 8000 --device cuda --jobs 1 --out checkpoint/kbody/kuramoto9_b1.csv &
  wait ;;
n26)   # node26 (2 x RTX 5090, 32 GB): the largest runs that fit only there
  K=checkpoint/kbody
  ( # spin teacher: the gated search with four times the steps at n = 384 (9.4 million candidate triples, about
    # 31 GB); if that does not fit, n = 320 (5.4 million)
    CUDA_VISIBLE_DEVICES=0 python tools/kbody_sweep.py --teachers hypergraph --students gated_long_closed_slow_x4 \
      --n 384 --N 38055 45255 53817 64000 76109 --seeds 1 --device cuda --jobs 1 --out $K/big_search384.csv
    if [ "$(wc -l < $K/big_search384.csv)" -le 1 ]; then
      CUDA_VISIBLE_DEVICES=0 python tools/kbody_sweep.py --teachers hypergraph --students gated_long_closed_slow_x4 \
        --n 320 --N 32000 38055 45255 53817 64000 --seeds 1 --device cuda --jobs 1 --out $K/big_search320.csv
    fi ) &
  # KAN at n = 512, the largest sample size (its data alone take 24 GB on the GPU)
  CUDA_VISIBLE_DEVICES=1 python tools/kbody_sweep.py --teachers hypergraph --students kan_x4_long --n 512 \
    --N 11585238 --seeds 2 --device cuda --jobs 1 --out $K/big_kan512_a.csv &
  # (the units on the true groups at n = 320 and 384 were run on the Mac: big_units384.csv)
  wait ;;
n3)    # node3 (4 x RTX 4090, 24 GB)
  K=checkpoint/kbody
  # KAN at n = 512: 8.2 million samples on one card, 4.1 and 5.8 million on another, two seeds each
  CUDA_VISIBLE_DEVICES=0 python tools/kbody_sweep.py --teachers hypergraph --students kan_x4_long --n 512 \
    --N 8192000 --seeds 2 --device cuda --jobs 1 --out $K/big_kan512_b.csv &
  CUDA_VISIBLE_DEVICES=1 python tools/kbody_sweep.py --teachers hypergraph --students kan_x4_long --n 512 \
    --N 4096000 5792619 --seeds 2 --device cuda --jobs 1 --out $K/big_kan512_c.csv &
  # oscillators, four times the steps: the ordered state at n = 192 (one sample size per card)
  CUDA_VISIBLE_DEVICES=2 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 192 --D 0.5 --N 4500 --device cuda --jobs 1 --out $K/kuramoto9_c0.csv &
  CUDA_VISIBLE_DEVICES=3 python tools/kuramoto_sweep.py --teachers kuramoto --students gated_long_closed_slow_x4 \
    --n 192 --D 0.5 --N 3150 --device cuda --jobs 1 --out $K/kuramoto9_c1.csv &
  # (the teacher with a pairwise coupling at n = 64 and 96 was run on the Mac: kuramoto9_pairs64.csv, _pairs96.csv)
  wait ;;
*) echo "usage: bash tools/nodes_sweep.sh node0|node1|node2|x4a|x4b|n26|n3"; exit 1 ;;
esac
echo done
