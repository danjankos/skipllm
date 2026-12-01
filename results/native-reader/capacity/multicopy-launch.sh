#!/usr/bin/env bash
# 3.2 Mbit FFN=1d follow-up (all report fine-tunes log copy / closed / replay losses separately).
#   GPU 0, 1 : existing multi e640 fixed26, report fine-tune 12,000 steps at LR 3e-4 and 1e-3.
#   GPU 2    : existing multi e640 fixed36, copy-only phase 2,000 steps, copy weight 8 (no new pre-training).
#   GPU 3, 4 : seed 147 multicopy pre-training (static26/split, full36/ref), then report fine-tunes
#              (fixed26 on GPU 3; fixed36 and dynamic on GPU 4).
#   GPU 5, 6 : seed 211, same as GPU 3, 4.
# multicopy = multi + copy-only reports whose supplied values are independent random tokens.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/multicopy.pids
: > "$PIDS"
detach() {  # gpu log command...
  local gpu=$1 log=$2; shift 2
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup "$@" > "$LOG/$log.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$log gpu=$gpu pid=$!"
}
FT="$PY -u native_reader_capacity_dynamic.py"
detach 0 mf-report-multi-fixed26-s12000-lr3e-4 $FT fixed26 --start 640 --entities 10000 --fmt multi --steps 12000 --lr 3e-4
detach 1 mf-report-multi-fixed26-s12000-lr1e-3 $FT fixed26 --start 640 --entities 10000 --fmt multi --steps 12000 --lr 1e-3
detach 2 mf-report-multi-fixed36-copy2000w8 $FT fixed36 --start 640 --entities 10000 --fmt multi --lr 3e-4 \
  --steps 4096 --copy-steps 2000 --copy-weight 8

pipeline() {  # gpu arm recipe seed finetune-arms...
  local gpu=$1 arm=$2 recipe=$3 seed=$4; shift 4
  local cmd="$PY -u native_reader_capacity_multiformat.py $arm $recipe multicopy --seed $seed"
  for ft in "$@"; do
    cmd="$cmd && $PY -u native_reader_capacity_dynamic.py $ft --start 640 --entities 10000 --fmt multicopy --seed $seed --lr 3e-4 > $LOG/mc-report-$ft-s$seed.log 2>&1"
  done
  detach "$gpu" "mc-pretrain-$arm-$recipe-s$seed" bash -c "$cmd"
}
pipeline 3 static26 split 147 fixed26
pipeline 4 full36 ref 147 fixed36 dynamic
pipeline 5 static26 split 211 fixed26
pipeline 6 full36 ref 211 fixed36 dynamic
