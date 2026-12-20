#!/bin/bash
# Two-stage search one layer up: stage 1, the first layer from an unsupervised independent component analysis of the
# training inputs (kbody.gated.ica_first_layer: an orthogonal W minimizing the hidden units' fourth moment, random
# orthogonal start, no targets); stage 2, the closed-start gated search on triples of those hidden units, the layer
# still trainable. Hypergraph teacher, n = 32, 48, 64, x = 2.6-29, two seeds, 48 runs (tools/kbody_sweep.py
# --hidden_ica); column ica_align = mean largest squared weight of a hidden unit after stage 1 (1 = one spin each).
#   CUDA:  tmux new -s khid3; bash tools/kbody_hidden_ica.sh cuda 2>&1 | tee log_kbody_hidden_ica.txt
# Output: checkpoint/kbody/hidden_ica.csv
set -e
cd "$(dirname "$0")/.."
python tools/kbody_sweep.py --hidden_ica --device ${1:-cuda} --jobs ${JOBS:-2}
echo done
