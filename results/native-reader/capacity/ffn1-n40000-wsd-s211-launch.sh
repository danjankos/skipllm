#!/usr/bin/env bash
# Seed-211 replication of the 12.8 Mbit FFN=1d WSD pair: static26/split vs full36/ref.
# Same schedule as seed 147: stable LR 1e-3; forks at 300 and 600 anneal over 40 exposures;
# the stable run anneals 1000->1040. Stable runs on GPUs 1, 3; their forks on GPUs 4, 5.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-n40000-wsd-s211.pids
: > "$PIDS"
driver() {  # gpu fork_gpu arm recipe seed
  local gpu=$1 fork_gpu=$2 arm=$3 recipe=$4 seed=$5
  local stable=results/native-reader/capacity/d192-n40000-s$seed/ffn1-$recipe-wsdstable/$arm
  local common=("$arm" "$recipe" --entities 40000 --seed "$seed" --ffn-mult 1)
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for stop in 300 600; do
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $stop \
      --wsd 1000 1040 --branch-tag stable
    cp "$stable/resume.pt" "$stable/resume-e$(printf %04d $stop).pt"
    CUDA_VISIBLE_DEVICES=$fork_gpu "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $((stop + 40)) \
      --wsd $stop $((stop + 40)) --branch-tag "fork$stop" --resume-from "$stable/resume-e$(printf %04d $stop).pt" \
      > "$LOG/ffn1-$recipe-$arm-n40000-s$seed-wsdfork$stop.log" 2>&1 &
  done
  CUDA_VISIBLE_DEVICES=$gpu "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures 1040 \
    --wsd 1000 1040 --branch-tag stable
  wait
}
for spec in "1 4 static26 split 211" "3 5 full36 ref 211"; do
  set -- $spec
  setsid nohup bash -c "$(declare -f driver); PY=$PY; LOG=$LOG; driver $*" \
    > "$LOG/ffn1-$4-$3-n40000-s$5-wsdstable.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "wsd driver $3/$4 seed=$5 gpu=$1 forks=gpu$2 pid=$!"
done
