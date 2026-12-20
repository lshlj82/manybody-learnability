#!/bin/bash
# Follow-up to tools/kuramoto_sweep.sh: (1) small training sets, N = 30..500, where the search and the oracle have
# not yet reached the noise floor (in the first scan both were exact from N = 1,000 on, so the threshold of the
# search on the triadic-only teacher is below the grid); (2) the ordered regime sampled from 512 Langevin chains
# instead of 64, so that the training snapshots cover many more basins of the potential (with 64 chains the
# pairwise student fits the training chains' basins and does not transfer to the test chains', FVU > 1).
#   CUDA (CPU job):   bash tools/kuramoto_sweep2.sh cpu 2>&1 | tee log_kuramoto2_cpu.txt
#   CUDA (GPU job):   bash tools/kuramoto_sweep2.sh gpu 1/2 2>&1 | tee log_kuramoto2_gpu.txt
#   Mac:               bash tools/kuramoto_sweep2.sh mps 2/2 2>&1 | tee log_kuramoto2_mac.txt
# Results: checkpoint/kbody/kuramoto2_mlp.csv, kuramoto2_gated.csv (CUDA machine), kuramoto2_gated_mac.csv (Mac).
set -e
cd "$(dirname "$0")/.."
MODE=${1:-cpu}
SHARD=${2:-1/1}
SMALL="30 60 125 250 500"
if [ "$MODE" = cpu ]; then
  OUT=checkpoint/kbody/kuramoto2_mlp.csv
  python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --D inf 1 0.5 --N $SMALL --jobs ${JOBS:-8} --out $OUT
  python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --D 1 0.5 --chains 512 --jobs ${JOBS:-8} --out $OUT
else
  if [ "$MODE" = mps ]; then DEV=mps; OUT=checkpoint/kbody/kuramoto2_gated_mac.csv
  else DEV=cuda; OUT=checkpoint/kbody/kuramoto2_gated.csv; fi
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --D inf 0.5 --N $SMALL --device $DEV --jobs ${JOBS:-2} \
    --shard $SHARD --out $OUT
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --D 0.5 --n 64 --chains 512 --device $DEV \
    --jobs ${JOBS:-2} --shard $SHARD --out $OUT
fi
echo done
