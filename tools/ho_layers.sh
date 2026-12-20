#!/bin/bash
# Where in depth do the three-body terms sit? CIFAR-10, the six 'crange' graphs (mean degree 8, clustering C 0.24-0.64):
# the term (4 per node, gated, FLOPs-matched) in the first relational-graph layer only or in the last one only, against
# the pairwise network trained on the same machine; the all-layer runs are those of wedge6 / deg8x24 (HO.LAYERS []).
#   configs: python tools/gen_ho_configs.py layers6 --graphs crange --variants pairwise tri wedge rand --per-node 4 --gate --seeds 3 --layers 1 3
#   42 configs x 3 seeds = 126 runs; two RTX 5090 at 3 jobs each: ~26 runs/hour, about 5 hours
#   tmux new -s ho_layers; bash tools/ho_layers.sh 2>&1 | tee log_ho_layers6.txt
#   tmux new -s ho_layers24; bash tools/ho_layers.sh layers24 2>&1 | tee log_ho_layers24.txt
#   analysis: python tools/ho_analysis.py --only layers6        (from the stored runs: --runs-dir docs/data/cifar_runs)
# On a shared machine, CORES=<list> pins every job and its data-loader workers to the given CPU cores.
set -e
cd "$(dirname "$0")/.."
# CORES=0,2,4-31 pins every job to those CPU cores (taskset); unset: no pinning
[ -n "$CORES" ] && export PYTHON="taskset -c $CORES python"
DIV=${1:-layers6}
if [ ! -d configs/baselines/cifar10/mlp_cifar10_ho/$DIV ]; then
  case $DIV in
    layers6)  python tools/gen_ho_configs.py layers6 --graphs crange --variants pairwise tri wedge rand --per-node 4 --gate \
                --seeds 3 --layers 1 3 ;;
    # pre-registered test of the first-layer clustering trend (docs/preregistration.md, test 2)
    #: the 24 deg8x24 graphs, terms in the first layer only, three seeds, 216 runs (~6 hours)
    layers24) python tools/gen_ho_configs.py layers24 --graphs deg8x24 --variants tri wedge rand --per-node 4 --gate \
                --seeds 3 --layers 1 ;;
    *) echo "unknown division $DIV"; exit 1 ;;
  esac
fi
GPUS="${GPUS:-0 1}" bash launch_parallel.sh mlp_cifar10_ho $DIV 1 ${JOBS:-6} ${WORKERS:-2}
