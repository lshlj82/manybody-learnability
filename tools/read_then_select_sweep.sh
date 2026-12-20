#!/bin/bash
# Read-then-select at n = 64, 96, 128 (tools/read_then_select.py), for a CUDA machine. Resumable.
#   tmux new -s rts
#   bash tools/read_then_select_sweep.sh cuda 2>&1 | tee log_read_then_select.txt
set -e
DEV=${1:-cuda}
for n in 64 96 128; do
  python tools/read_then_select.py --ns $n --mults 4,8,16,32,64 --seeds 2 --device $DEV
done
echo done
