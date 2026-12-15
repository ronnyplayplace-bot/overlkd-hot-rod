#!/bin/bash
# ROWS sweep: x cached in registers across ROWS rows (gate_up shape, wave32).
B=$(dirname "$0")/build; D=$(dirname "$0")
for c in 1 4 5 2; do
  if [ $c = 1 ]; then L=32; T=2; else L=32; T=1; fi
  for R in 1 2 4 8; do
    o=$B/r_c${c}_R$R.spv
    glslc --target-env=vulkan1.2 -O -DCODEC=$c -DLPR=${L}u -DT=${T}u -DROWS=${R}u -o $o $D/bcq_gemv.comp || exit 1
    BCQ_ROWS=$R BCQ_WAVE=32 $B/bcq_bench $o $c 1024 2048 8 $L $T 1 2>&1 | tr "\n" " "; echo
  done
done
