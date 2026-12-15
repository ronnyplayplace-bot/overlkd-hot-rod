#!/bin/bash
# Register-cached x (no LDS) on the down shape: N=2048 K=512, per-expert x (wave32).
B=$(dirname "$0")/build; D=$(dirname "$0")
run() { o=$B/d_c$1_l$2_t$3_R$4.spv
  glslc --target-env=vulkan1.2 -O -DCODEC=$1 -DLPR=$2u -DT=$3u -DROWS=$4u -o $o $D/bcq_gemv.comp || exit 1
  BCQ_ROWS=$4 BCQ_WAVE=32 $B/bcq_bench $o $1 2048 512 8 $2 $3 0 2>&1 | grep -v check; }
for R in 1 2; do run 1 16 1 $R; done
for c in 4 2 5; do for R in 1 2 4; do run $c 8 1 $R; done; done
