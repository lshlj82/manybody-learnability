#!/bin/bash
# The search one layer up with the first layer started at the identity plus eps times the random initialization
# (eps = 0, 0.5, 1; students gated_hidden_id{0,05,1}_long_closed_slow): does the search survive once the hidden basis is
# the spin basis, and how far from it can it start? Hypergraph teacher, n = 32, 48, 64, x = 2.6-29, one seed, 72 runs
# (tools/kbody_sweep.py --hidden_id).
#   CUDA:  tmux new -s khid2; bash tools/kbody_hidden_id.sh cuda 2>&1 | tee log_kbody_hidden_id.txt
# Output: checkpoint/kbody/hidden_id.csv
set -e
cd "$(dirname "$0")/.."
python tools/kbody_sweep.py --hidden_id --device ${1:-cuda} --jobs ${JOBS:-2}
echo done
