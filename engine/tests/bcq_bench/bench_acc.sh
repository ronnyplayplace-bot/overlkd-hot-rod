#!/bin/bash
B=$(dirname "$0")/build; D=$(dirname "$0")
for cfg in "1 32 2" "1 16 1" "2 32 1" "4 32 1" "5 32 1" "4 16 2"; do set -- $cfg
  glslc --target-env=vulkan1.2 -O -DCODEC=$1 -DLPR=$2u -DT=$3u -o $B/c$1_l$2_t$3.spv $D/bcq_gemv.comp || exit 1; done
for cfg in "1 32 2" "2 32 1" "4 32 1" "5 32 1" "4 16 2"; do set -- $cfg
  BCQ_WAVE=32 $B/bcq_bench $B/c$1_l$2_t$3.spv $1 1024 2048 8 $2 $3 1 2>&1 | tr "\n" " "; echo; done
BCQ_WAVE=32 $B/bcq_bench $B/c1_l16_t1.spv 1 2048 512 8 16 1 0 2>&1 | tr "\n" " "; echo
