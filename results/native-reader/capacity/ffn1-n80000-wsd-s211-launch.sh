#!/usr/bin/env bash
# 25.6 Mbit (80,000 entities) capacity ceiling, FFN=1d, queries-only pre-training, seed 211, GPUs 6 and 7 (one arm each).
# Nominal load 4.2 bits/param for static26 (6.07M) and 3.2 for full36 (8.10M): both should saturate.
# Both arms use the split recipe. WSD: stable LR 1e-3 (stable run stops at 600, never anneals);
# forks at 300 and 600 anneal over 40 exposures from a snapshot with the optimizer state.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-n80000-wsd-s211.pids
: > "$PIDS"
driver() {  # gpu arm recipe seed
  local gpu=$1 arm=$2 recipe=$3 seed=$4
  local stable=results/native-reader/capacity/d192-n80000-s$seed/ffn1-$recipe-wsdstable/$arm
  local common=("$arm" "$recipe" --entities 80000 --seed "$seed" --ffn-mult 1)
  export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for stop in 300 600; do
    "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $stop --wsd 1000 1040 --branch-tag stable
    cp "$stable/resume.pt" "$stable/resume-e$(printf %04d $stop).pt"
    "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $((stop + 40)) --wsd $stop $((stop + 40)) \
      --branch-tag "fork$stop" --resume-from "$stable/resume-e$(printf %04d $stop).pt" \
      > "$LOG/ffn1-$recipe-$arm-n80000-s$seed-wsdfork$stop.log" 2>&1 &
  done
  wait
}
for spec in "6 static26 split 211" "7 full36 split 211"; do
  set -- $spec
  setsid nohup bash -c "$(declare -f driver); PY=$PY; LOG=$LOG; driver $*" \
    > "$LOG/ffn1-$3-$2-n80000-s$4-wsdstable.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "wsd driver $2/$3 n80000 seed=$4 gpu=$1 pid=$!"
done
