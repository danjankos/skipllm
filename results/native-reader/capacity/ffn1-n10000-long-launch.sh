#!/usr/bin/env bash
# 3.2 Mbit FFN=1d, to 1500 exposures: 2 depths x 2 recipes x seeds 147/211.
# Seed-147 static26/ref and full36/split resume from their e500 state.
# GPUs are shared (VRAM < 50% in use when launched); several runs per GPU.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-n10000-long.pids
: > "$PIDS"
GPUS=(0 3 0 3 0 3 1 6)
i=0
for seed in 147 211; do
  for pair in "static26 ref" "full36 split" "full36 ref" "static26 split"; do
    set -- $pair
    gpu=${GPUS[i]}
    name="ffn1-$2-$1-n10000-s$seed-e1500"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      nohup "$PY" -u native_reader_capacity_ffn.py "$1" "$2" --entities 10000 --seed "$seed" --ffn-mult 1 \
      --exposures 1500 > "$LOG/$name.log" 2>&1 < /dev/null &
    echo "$!" >> "$PIDS"
    echo "$name gpu=$gpu pid=$!"
    i=$((i + 1))
  done
done
