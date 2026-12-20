#!/bin/bash
# The ranking threshold against n: screen, unit ranking and kept gates at n = 64, 96, 128 (tools/ho_thresholds.py).
# Recipe 'gated' (half-open gates, 1x training) at n = 64, as in read_then_select; at n >= 96, where the full rate
# diverges, both reduced-rate half-open recipes, 1x ('gated_slow') and 5x ('gated_long_slow') training: which one
# ranks the groups, and when. For a CUDA machine.
#   tmux new -s horank
#   bash tools/ho_rank_sweep.sh 2>&1 | tee log_ho_rank.txt
set -e
OUT=docs/data/ho_thresholds_large.csv
python tools/ho_thresholds.py --ns 64 --mults 4,8,16,32,64 --seeds 2 --student gated --device cuda --out $OUT
for st in gated_slow gated_long_slow; do
  python tools/ho_thresholds.py --ns 96,128 --mults 4,8,16,32,64 --seeds 2 --student $st --device cuda --out $OUT
done
echo done
