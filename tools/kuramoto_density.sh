#!/bin/sh
# Does the selection threshold of the oscillator search depend on the density of the triangles? The gated search on
# the triadic-only teacher with uniform phases at m = n/4, n/2, and n triangles, n = 32, 48, 64, three teacher
# realizations, on one grid in x = N / [m ln(E/m)] (162 runs; finished runs are skipped when the command is repeated).
#   tools/kuramoto_density.sh [jobs]                 on the CPU, the three densities one after the other
#                                                    (jobs: parallel runs, default 8)
#   DEVICE=cuda tools/kuramoto_density.sh [jobs]     on NVIDIA GPUs, the three densities at once, spread over NGPU
#                                                    cards (default 2), with `jobs` parallel runs each (default 2)
#   DEVICE=mps tools/kuramoto_density.sh [jobs]      on the GPU of a Mac, the three densities at once (start it from a
#                                                    Terminal window, not from tmux, so that it is not confined to the
#                                                    efficiency cores)
#   STUDENT=gated_long_closed_slow_nomlp ...         another student (default: the search with its MLP); the files
#                                                    then carry the student's suffix, e.g. kuramoto_density_nomlp_0.5.csv
#   X="1 1.4 2 2.8 4 5.7 8" ...                      another grid in x (default 1.4 2 2.8 4 5.7 8)
#   on a node:  tmux new -d -s density 'tools/kuramoto_density.sh 16 2>&1 | tee kuramoto_density.log'
# Analysis: python tools/kbody_density.py --teacher kuramoto checkpoint/kbody/kuramoto_density_*.csv
#           python tools/kbody_density.py --teacher kuramoto --student gated_long_closed_slow_nomlp \
#               checkpoint/kbody/kuramoto_density_nomlp_*.csv
cd "$(dirname "$0")/.." || exit 1
ST=${STUDENT:-gated_long_closed_slow}
case $ST in gated_long_closed_slow) TAG= ;; *) TAG=${ST#gated_long_closed_slow_}_ ;; esac
sweep() {   # $1 = density, $2 = parallel runs, further arguments are passed on
  d=$1; j=$2; shift 2
  python tools/kuramoto_sweep.py --teachers kuramoto 'kuramoto#1' 'kuramoto#2' --students "$ST" \
    --n 32 48 64 --D inf --m_per_n "$d" --x ${X:-1.4 2 2.8 4 5.7 8} --jobs "$j" \
    --out "checkpoint/kbody/kuramoto_density_$TAG$d.csv" "$@"
}
case ${DEVICE:-cpu} in
cuda)
  g=0
  for d in 0.25 0.5 1.0; do
    CUDA_VISIBLE_DEVICES=$g sweep $d "${1:-2}" --device cuda &
    g=$(( (g + 1) % ${NGPU:-2} ))
  done
  wait ;;
mps)
  for d in 0.25 0.5 1.0; do
    sweep $d "${1:-1}" --device mps &
  done
  wait ;;
*)
  for d in 0.25 0.5 1.0; do
    sweep $d "${1:-8}"
  done ;;
esac
