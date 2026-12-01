#!/usr/bin/env bash
# Launch the 12-run seed replication (2 recipes x 2 depths x 3 seeds) on GPUs 0-6.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
mkdir -p "$LOG"
i=0
for seed in 147 211 283; do
  for recipe in ref split; do
    for arm in static26 full36; do
      gpu=$((i % 7))
      name="seeds-$recipe-$arm-s$seed"
      CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        nohup "$PY" -u native_reader_capacity_seed_sweep.py "$arm" "$recipe" --seed "$seed" \
        > "$LOG/$name.log" 2>&1 < /dev/null &
      echo "$name gpu=$gpu pid=$!"
      i=$((i + 1))
    done
  done
done
