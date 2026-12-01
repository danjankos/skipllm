#!/usr/bin/env bash
# FFN=1d capacity ladder: 1.6 / 3.2 / 6.4 Mbit x (static26 ref, full36 split), seed 147, 500 exposures.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1.pids
: > "$PIDS"
gpu=0
for n in 5000 10000 20000; do
  for pair in "static26 ref" "full36 split"; do
    set -- $pair
    name="ffn1-$2-$1-n$n-s147"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      nohup "$PY" -u native_reader_capacity_ffn.py "$1" "$2" --entities "$n" --ffn-mult 1 --exposures 500 \
      > "$LOG/$name.log" 2>&1 < /dev/null &
    echo "$!" >> "$PIDS"
    echo "$name gpu=$gpu pid=$!"
    gpu=$((gpu + 1))
  done
done
