#!/bin/bash
# Kuramoto teachers with hidden triadic couplings (kbody/kuramoto.py, tools/kuramoto_sweep.py): the scan over the
# noise strength D (infinity: uniform phases; 1: the triangles half ordered; 0.5: ordered), n = 32, 48, 64, both
# teachers, N = 1000..32000. Two jobs, in two tmux sessions on a CUDA machine: the MLP students on the CPU and the gated
# search on the GPU (double backpropagation over C(n, 3) candidate potentials; a few minutes per run at n = 64).
# The Langevin snapshots are simulated once per (teacher, n, D, N) and cached in checkpoint/kbody/mc_cache; start
# the CPU job first so that the GPU job finds them in the cache.
#   tmux new -s kura_cpu  ; bash tools/kuramoto_sweep.sh cpu 2>&1 | tee log_kuramoto_cpu.txt
#   tmux new -s kura_gpu  ; bash tools/kuramoto_sweep.sh gpu 2>&1 | tee log_kuramoto_gpu.txt
# Results: checkpoint/kbody/kuramoto_mlp.csv and kuramoto_gated.csv (one file per job).
set -e
cd "$(dirname "$0")/.."
D="inf 1 0.5"
if [ "${1:-cpu}" = cpu ]; then
  python tools/kuramoto_sweep.py --students pairwise_x4_long oracle --D $D --jobs ${JOBS:-8} --out checkpoint/kbody/kuramoto_mlp.csv
else
  python tools/kuramoto_sweep.py --students gated_long_closed_slow --D $D --device cuda --jobs ${JOBS:-2} --out checkpoint/kbody/kuramoto_gated.csv
fi
echo done
