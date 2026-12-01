#!/usr/bin/env bash
# Extend the best recipe per depth (ref/static26, split/full36) from e250 to e500 for three seeds.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/seeds-extend500.pids
: > "$PIDS"
gpu=0
for seed in 147 211 283; do
  for pair in "ref static26" "split full36"; do
    set -- $pair
    name="seeds-$1-$2-s$seed-e500"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      nohup "$PY" -u native_reader_capacity_seed_sweep.py "$2" "$1" --seed "$seed" --exposures 500 \
      > "$LOG/$name.log" 2>&1 < /dev/null &
    echo "$!" >> "$PIDS"
    echo "$name gpu=$gpu pid=$!"
    gpu=$((gpu + 1))
  done
done
