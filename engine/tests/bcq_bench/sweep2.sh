#!/bin/bash
# P0.2 codec sweep, 1.5 s clock warm-up, chained timing, wave64 and wave32.
B=$(dirname "$0")/build
r() { BCQ_WAVE=$1 $B/bcq_bench $B/c$2_l$6_t$7.spv $2 $3 $4 $5 $6 $7 $8 2>&1 | grep -v '^check' | sed "s/^/$9 /"; }
for w in 64 32; do
  for lt in "32 2" "16 4"; do set -- $lt; for c in 0 1; do r $w $c 1024 2048 8 $1 $2 1 gate_up; done; done
  for lt in "32 1" "16 2"; do set -- $lt; for c in 2 3; do r $w $c 1024 2048 8 $1 $2 1 gate_up; done; done
  for lt in "16 1" "4 4"; do set -- $lt; for c in 0 1; do r $w $c 2048 512 8 $1 $2 0 down; done; done
  for lt in "8 1" "4 2"; do set -- $lt; for c in 2 3; do r $w $c 2048 512 8 $1 $2 0 down; done; done
done
