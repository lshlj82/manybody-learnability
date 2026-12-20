#!/bin/bash
# Two more checks for a machine with one RTX 3080:
#   (a) capacity controls of the pairwise MLP's failure on the triadic-only teacher (CPU): 16x the parameters with 10x
#       the training (pairwise_x16_long) and a four-hidden-layer MLP (pairwise_deep4), n = 32 and 48, D = infinity,
#       N = 8,000-32,000. If neither learns the drift, the failure is the inductive bias, not the budget or the depth.
#   (b) a second training seed of the gate-recording runs with the MLP (GPU): n = 64, D = infinity and 0.5, both
#       teachers, N = 250-8,000, for the opening-time analysis of the race model (KBODY_SAVE_OPEN).
#   tmux new -s k6_cpu; bash tools/kuramoto_sweep6.sh cpu 2>&1 | tee log_kuramoto6_cpu.txt   -> checkpoint/kbody/kuramoto6_mlp.csv
#   tmux new -s k6_gpu; bash tools/kuramoto_sweep6.sh gpu 2>&1 | tee log_kuramoto6_gpu.txt   -> checkpoint/kbody/kuramoto_gates.csv
#                                                                                              and kuramoto_gates/*_s1.npz
set -e
cd "$(dirname "$0")/.."
MODE=${1:-cpu}
if [ "$MODE" = cpu ]; then
  python tools/kuramoto_sweep.py --students pairwise_x16_long pairwise_deep4 --teachers kuramoto --n 32 48 --D inf \
    --N 8000 16000 32000 --jobs ${JOBS:-6} --out checkpoint/kbody/kuramoto6_mlp.csv
else
  export KBODY_SAVE_OPEN=checkpoint/kbody/kuramoto_gates
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --n 64 --D inf 0.5 --N 250 500 1000 2000 4000 8000 \
    --seed-ids 1 --device cuda --jobs ${JOBS:-2} --out checkpoint/kbody/kuramoto_gates.csv
fi
echo done
