#!/usr/bin/env bash
# 12.8 Mbit (40,000 entities), FFN=1d, seed 147.
#   1. Per-depth best recipes at FFN=1d (from the 3.2 Mbit 2x2): static26/split, full36/ref, to e1000. GPUs 0, 1.
#   2. LR-vs-capacity control: once static26/ref reaches e1000, continue 300 exposures at constant LR 3e-4
#      with a fresh optimizer (branch ffn1-ref-const0.0003). GPU 5. Waits at most 2 h for the parent.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-n40000-best.pids
: > "$PIDS"
run() {  # gpu name args...
  local gpu=$1 name=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nohup "$PY" -u native_reader_capacity_ffn.py "$@" > "$LOG/$name.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "$name gpu=$gpu pid=$!"
}
run 0 ffn1-split-static26-n40000-s147-e1000 static26 split --entities 40000 --seed 147 --ffn-mult 1 --exposures 1000
run 1 ffn1-ref-full36-n40000-s147-e1000 full36 ref --entities 40000 --seed 147 --ffn-mult 1 --exposures 1000

PARENT=results/native-reader/capacity/d192-n40000-s147/ffn1-ref/static26/done-e1000.json
NAME=ffn1-ref-const3e-4-static26-n40000-s147-e1300
nohup bash -c '
  for i in $(seq 720); do
    if test -f "$1"; then
      export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      exec "$2" -u native_reader_capacity_ffn.py static26 ref --entities 40000 --seed 147 --ffn-mult 1 \
        --exposures 1300 --const-lr 3e-4 --parent "$1"
    fi
    sleep 10
  done
  echo "parent never appeared" >&2; exit 1' const-wait "$PARENT" "$PY" > "$LOG/$NAME.log" 2>&1 < /dev/null &
echo "$!" >> "$PIDS"
echo "$NAME gpu=5 (waits for parent) pid=$!"
