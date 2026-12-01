#!/usr/bin/env bash
# After each 3.2 Mbit multi/queries-format pre-training run reaches e640 (annealed), start report
# fine-tuning on the same GPU (LR 3e-4, 3072 steps, entities e % 10 == 9 held out of training reports).
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/multiformat-report.pids
: > "$PIDS"
BASE=results/native-reader/capacity/d192-n10000-s147
wait_then() {  # gpu done-file arm fmt
  local gpu=$1 done=$2 arm=$3 fmt=$4
  local name="mf-report-$fmt-$arm"
  setsid nohup bash -c '
    for i in $(seq 1080); do
      if test -f "$1"; then
        export CUDA_VISIBLE_DEVICES=$2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        exec "$5" -u native_reader_capacity_dynamic.py "$3" --start 640 --lr 3e-4 --entities 10000 --fmt "$4"
      fi
      sleep 10
    done
    echo "pre-training never finished" >&2; exit 1' wait "$done" "$gpu" "$arm" "$fmt" "$PY" \
    > "$LOG/$name.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "$name gpu=$gpu pid=$!"
}
wait_then 0 $BASE/ffn1-split-fmt-multi/static26/done-e640.json fixed26 multi
wait_then 2 $BASE/ffn1-ref-fmt-multi/full36/done-e640.json fixed36 multi
wait_then 2 $BASE/ffn1-ref-fmt-multi/full36/done-e640.json dynamic multi
wait_then 4 $BASE/ffn1-split-fmt-queries/static26/done-e640.json fixed26 queries
wait_then 5 $BASE/ffn1-ref-fmt-queries/full36/done-e640.json fixed36 queries
