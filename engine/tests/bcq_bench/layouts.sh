#!/bin/bash
# Layout sweep: NAT vs XCOAL (coalesced x) vs RPL (row per lane, uniform x), x in DEVICE_LOCAL.
# usage: layouts.sh [codecs]   e.g. layouts.sh "1 4 2 5"
B=$(dirname "$0")/build; D=$(dirname "$0")
CODECS=${1:-"1 4 2 5"}
run() { # label codec N K xshared lay lpr t rows wg u
  local o=$B/v_c$2_y$6_l$7_t$8_r$9_w${10}_u${11}.spv
  glslc --target-env=vulkan1.2 -O -DCODEC=$2 -DLAYOUT=$6 -DLPR=$7u -DT=$8u -DROWS=$9u -DWG=${10}u -DU=${11}u -o $o $D/bcq_gemv.comp || exit 1
  printf '%-8s ' $1
  BCQ_LAYOUT=$6 BCQ_ROWS=$9 BCQ_WG=${10} BCQ_WAVE=32 $B/bcq_bench $o $2 $3 $4 8 $7 $8 $5 2>&1 \
    | sed 's/check: rel rms err \([0-9.e+-]*\)/err=\1/' | tr '\n' ' ' | awk '{print}'
}
for c in $CODECS; do
  if [ $c = 1 ] || [ $c = 6 ]; then wpl=32; gl=32; gt=2; dl=16; dt=1; else wpl=64; gl=32; gt=1; dl=8; dt=1; fi
  for y in 0 1; do for r in 1 2; do run gate_up $c 1024 2048 1 $y $gl $gt $r 256 1; done; done
  for w in 64 128; do for u in 2 4; do run gate_up $c 1024 2048 1 2 1 $((2048/wpl)) 1 $w $u; done; done
  for y in 0 1; do for r in 1 2; do run down $c 2048 512 0 $y $dl $dt $r 256 1; done; done
  for w in 64 128; do for u in 2 4; do run down $c 2048 512 0 2 1 $((512/wpl)) 1 $w $u; done; done
done
