#!/usr/bin/env bash
# Report fine-tuning pilot on the seed-147 12.8 Mbit FFN=1d WSD checkpoints (native_reader_capacity_dynamic.py).
#   GPU 4: from annealed e1040 at LR 1e-4 -> fixed26, fixed36, dynamic (template route).
#   GPU 5: from pre-anneal e1000 at LR 1e-3 (the fine-tune's cosine doubles as the anneal) -> fixed26, dynamic.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/report-dynamic.pids
: > "$PIDS"
run() {  # gpu arm start lr
  local name="report-dynamic-$2-e$3-lr$4"
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup "$PY" -u \
    native_reader_capacity_dynamic.py "$2" --start "$3" --lr "$4" > "$LOG/$name.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "$name gpu=$1 pid=$!"
}
run 4 fixed26 1040 1e-4
run 4 fixed36 1040 1e-4
run 4 dynamic 1040 1e-4
run 5 fixed26 1000 1e-3
run 5 dynamic 1000 1e-3
