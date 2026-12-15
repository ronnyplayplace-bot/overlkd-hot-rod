#!/bin/bash
# BCQ P0.2 sweep: builds every (codec, LPR, T) variant and times the three decode shapes.
# usage: tests/bcq_bench/run.sh [outfile]   (set RADV_PERFTEST=cswave32 for wave32)
set -e
D=$(cd "$(dirname "$0")" && pwd); B=$D/build; mkdir -p "$B"
cc -O2 -o "$B/bcq_bench" "$D/bcq_bench.c" -lvulkan -lm
spv() { # codec lpr t
    local o=$B/c$1_l$2_t$3.spv
    [ -f "$o" ] || glslc --target-env=vulkan1.2 -O -DCODEC=$1 -DLPR=$2u -DT=$3u -o "$o" "$D/bcq_gemv.comp"
    echo "$o"
}
run() { # codec N K n_mat lpr t xshared label
    printf '%-8s ' "$8"; "$B/bcq_bench" "$(spv $1 $5 $6)" $1 $2 $3 $4 $5 $6 $7 2>&1 | tr '\n' ' '; echo
}
for c in 0 1; do for lt in "32 2" "16 4" "8 8"; do set -- $lt; run $c 1024 2048 8 $1 $2 1 gate_up; done; done
for c in 2 3; do for lt in "32 1" "16 2" "8 4"; do set -- $lt; run $c 1024 2048 8 $1 $2 1 gate_up; done; done
for c in 0 1; do for lt in "16 1" "8 2" "4 4"; do set -- $lt; run $c 2048 512 8 $1 $2 0 down; done; done
for c in 2 3; do for lt in "8 1" "4 2" "2 4"; do set -- $lt; run $c 2048 512 8 $1 $2 0 down; done; done
for c in 0 1; do for lt in "32 2" "16 4" "8 8"; do set -- $lt; run $c 8192 2048 1 $1 $2 1 trunk; done; done
for c in 2 3; do for lt in "32 1" "16 2" "8 4"; do set -- $lt; run $c 8192 2048 1 $1 $2 1 trunk; done; done
