#!/bin/bash
# A second training seed (seed 1) for the first Kuramoto scan (tools/kuramoto_sweep.sh: n = 32, 48, 64; D = infinity,
# 1, 0.5; both teachers; N = 1,000..32,000), written to separate files so that the shards of the search stay as they
# were. a CUDA machine: CPU job and GPU job; Mac: the other half of the search.
#   CUDA: tmux new -s ks1_cpu; bash tools/kuramoto_sweep_seed1.sh cpu 2>&1 | tee log_kuramoto_s1_cpu.txt
#   CUDA: tmux new -s ks1_gpu; bash tools/kuramoto_sweep_seed1.sh gpu 2>&1 | tee log_kuramoto_s1_gpu.txt
#   Mac:   tmux new -s ks1_mac; bash tools/kuramoto_sweep_seed1.sh mps 2>&1 | tee log_kuramoto_s1_mac.txt
set -e
cd "$(dirname "$0")/.."
D="inf 1 0.5"
case "${1:-cpu}" in
  cpu) python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --D $D --seed-ids 1 --jobs ${JOBS:-8} \
         --out checkpoint/kbody/kuramoto_s1_mlp.csv ;;
  gpu) python tools/kuramoto_sweep.py --students gated_long_closed_slow --D $D --seed-ids 1 --device cuda \
         --jobs ${JOBS:-2} --shard 1/2 --out checkpoint/kbody/kuramoto_s1_gated.csv ;;
  mps) python tools/kuramoto_sweep.py --students gated_long_closed_slow --D $D --seed-ids 1 --device mps \
         --jobs ${JOBS:-2} --shard 2/2 --out checkpoint/kbody/kuramoto_s1_gated_mac.csv ;;
esac
echo done
