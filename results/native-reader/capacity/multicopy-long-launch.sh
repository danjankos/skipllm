#!/usr/bin/env bash
# Longer report fine-tunes on the multicopy e640 checkpoints: 12,000 steps at LR 1e-3, the setting
# that took the multi fixed26 to 1536/1536 held-out closed-book recall. Seeds 147 and 211.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/multicopy-long.pids
: > "$PIDS"
run() {  # gpu arm seed
  local name="mc-report-$2-s$3-s12000-lr1e-3"
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup "$PY" -u \
    native_reader_capacity_dynamic.py "$2" --start 640 --entities 10000 --fmt multicopy --seed "$3" \
    --steps 12000 --lr 1e-3 > "$LOG/$name.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$name gpu=$1 pid=$!"
}
run 0 fixed26 147
run 1 fixed36 147
run 2 fixed26 211
run 3 fixed36 211
run 5 dynamic 147
run 5 dynamic 211
