#!/bin/bash
# The gated search one layer up: k-body units on triples of learned linear hidden units (h = n and h = 2n), against the
# input-level search on the same grid; hypergraph teacher, n = 32, 48, 64, one seed (tools/kbody_sweep.py --hidden).
#   CUDA:  tmux new -s khid; bash tools/kbody_hidden.sh cuda 2>&1 | tee log_kbody_hidden.txt
#   Mac:    bash tools/kbody_hidden.sh mps
# Output: checkpoint/kbody/hidden.csv (columns top_share and degree_share: how much of an open hidden unit's cubic
# polynomial sits on its dominant spin triple, and on distinct-spin triples at all).
set -e
cd "$(dirname "$0")/.."
python tools/kbody_sweep.py --hidden --device ${1:-cuda} --jobs ${JOBS:-2}
echo done
