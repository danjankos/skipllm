#!/usr/bin/env bash
# Fill idle GPUs while the 3.2 Mbit runs finish (FFN=1d, seed 147, static26/ref vs full36/split).
#   A: 6.4 Mbit (20,000 entities) resumes from e500 to e1500 on GPUs 1, 2.
#   B: 12.8 Mbit (40,000 entities) from scratch to e1000 on GPUs 4, 6.
#      Nominal 2.11 bits/param for static26 (6.07M) and 1.58 for full36 (8.10M).
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-tail.pids
: > "$PIDS"
launch() {  # gpu arm recipe entities exposures
  local name="ffn1-$3-$2-n$4-s147-e$5"
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nohup "$PY" -u native_reader_capacity_ffn.py "$2" "$3" --entities "$4" --seed 147 --ffn-mult 1 \
    --exposures "$5" > "$LOG/$name.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "$name gpu=$1 pid=$!"
}
launch 1 static26 ref 20000 1500
launch 2 full36 split 20000 1500
launch 4 static26 ref 40000 1000
launch 6 full36 split 40000 1000
