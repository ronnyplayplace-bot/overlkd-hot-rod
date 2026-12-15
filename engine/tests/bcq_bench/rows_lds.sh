#!/bin/bash
# x staged in LDS + register reuse across ROWS rows (gate_up and down shapes, wave32).
B=$(dirname "$0")/build; D=$(dirname "$0")
run() { # codec lpr t rows N K xshared label
  o=$B/l_c$1_l$2_t$3_R$4.spv
  glslc --target-env=vulkan1.2 -O -DXLDS -DCODEC=$1 -DLPR=$2u -DT=$3u -DROWS=$4u -o $o $D/bcq_gemv.comp || exit 1
  printf '%-8s ' $8; BCQ_ROWS=$4 BCQ_WAVE=32 $B/bcq_bench $o $1 $5 $6 8 $2 $3 $7 2>&1 | tr "\n" " "; echo
}
for R in 1 2 4; do run 1 32 2 $R 1024 2048 1 gate_up; done
for c in 4 2 5; do for R in 1 2 4; do run $c 32 1 $R 1024 2048 1 gate_up; done; done
for R in 1 2; do run 1 16 1 $R 2048 512 0 down; done
for c in 4 2; do for R in 1 2 4; do run $c 8 1 $R 2048 512 0 down; done; done
