#!/usr/bin/env bash
# 12.8 Mbit, FFN=1d, seed 147, best recipe per depth (static26/split, full36/ref) with WSD:
# stable LR 1e-3, cosine to 1e-4. The stable run anneals itself over 1000->1040; forks at
# 300 and 600 anneal over 40 exposures from a snapshot of the stable run's optimizer state.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/ffn1-n40000-wsd.pids
: > "$PIDS"
driver() {  # gpu arm recipe
  local gpu=$1 arm=$2 recipe=$3
  local stable=results/native-reader/capacity/d192-n40000-s147/ffn1-$recipe-wsdstable/$arm
  local common=("$arm" "$recipe" --entities 40000 --seed 147 --ffn-mult 1)
  export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for stop in 300 600; do
    "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $stop --wsd 1000 1040 --branch-tag stable
    cp "$stable/resume.pt" "$stable/resume-e$(printf %04d $stop).pt"
    "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures $((stop + 40)) --wsd $stop $((stop + 40)) \
      --branch-tag "fork$stop" --resume-from "$stable/resume-e$(printf %04d $stop).pt" \
      > "$LOG/ffn1-$recipe-$arm-n40000-wsdfork$stop.log" 2>&1 &
  done
  "$PY" -u native_reader_capacity_ffn.py "${common[@]}" --exposures 1040 --wsd 1000 1040 --branch-tag stable
  wait
}
for spec in "4 static26 split" "5 full36 ref"; do
  set -- $spec
  setsid nohup bash -c "$(declare -f driver); PY=$PY; LOG=$LOG; driver $1 $2 $3" \
    > "$LOG/ffn1-$3-$2-n40000-wsdstable.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"
  echo "wsd driver $2/$3 gpu=$1 pid=$!"
done
