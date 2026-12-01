#!/usr/bin/env bash
# Mixed-report mid-training (native_reader_capacity_mixreport.py) on every 12.8 Mbit multicopy mother, then
# a teacher-forced ladder on held-out and pool entities, then plain report fine-tunes (12,000 steps, LR 3e-4,
# no keyed curriculum) on the mid-trained weights. Mid-training: e1040 -> stable to e1140 -> anneal to e1180.
#   seed 147: static26/split (fixed26) GPU 0, full36/ref (fixed36, dynamic) GPU 1
#   seed 211: static26/split GPU 2, full36/split GPU 3, full36/ref GPU 4 (ladder only, statement-failed mother)
#   seed 283: static26/split GPU 5, full36/split GPU 6 (statement-failed mother, still fine-tuned)
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
CAP=results/native-reader/capacity
LOG=$CAP/logs
PIDS=$LOG/mixreport.pids
: > "$PIDS"
chain() {  # gpu arm recipe seed finetunes...
  local gpu=$1 arm=$2 recipe=$3 seed=$4; shift 4
  local out=$CAP/d192-n40000-s$seed/ffn1-$recipe-fmt-multicopy-mixrep/$arm
  local cmd="$PY -u native_reader_capacity_mixreport.py $arm $recipe --seed $seed"
  for flag in "" "--heldout"; do
    cmd="$cmd && $PY -u native_reader_capacity_ladder.py $out/ladder${flag:+-heldout}.json $seed:$arm:$out/e1180.safetensors $flag"
  done
  for ft in "$@"; do
    cmd="$cmd && $PY -u native_reader_capacity_dynamic.py $ft --start 1180 --entities 40000 --fmt multicopy-mixrep --seed $seed --recipe36 $recipe --steps 12000 --lr 3e-4 --cuda-graphs > $LOG/mixrep-ft-$ft-s$seed-$recipe.log 2>&1"
  done
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$cmd" \
    > "$LOG/mixrep-$arm-$recipe-s$seed.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "mixrep $arm/$recipe seed=$seed gpu=$gpu pid=$! finetunes: $*"
}
chain 0 static26 split 147 fixed26
chain 1 full36 ref 147 fixed36 dynamic
chain 2 static26 split 211 fixed26
chain 3 full36 split 211 fixed36 dynamic
chain 4 full36 ref 211
chain 5 static26 split 283 fixed26
chain 6 full36 split 283 fixed36 dynamic
