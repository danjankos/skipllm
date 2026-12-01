#!/usr/bin/env bash
# GPU 7 became free: third seed (283) for the 12.8 Mbit multicopy comparison, same pipeline as part A of
# overnight-launch.sh (static26/split and full36/split; WSD to 1000, anneal 1000->1040, then 12,000-step
# report fine-tunes at LR 3e-4 and the layer-18 selector). Outputs on /srv via symlinks.
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
CAP=results/native-reader/capacity
mkdir -p "$CAP/d192-n40000-s283"
for n in ffn1-split-fmt-multicopy report-dynamic-fmt-multicopy; do
  mkdir -p "/srv/zhuoxu/skipllm-capacity/d192-n40000-s283/$n"
  [ -e "$CAP/d192-n40000-s283/$n" ] || ln -s "/srv/zhuoxu/skipllm-capacity/d192-n40000-s283/$n" "$CAP/d192-n40000-s283/$n"
done
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=$CAP/logs
PIDS=$LOG/overnight-gpu7.pids
: > "$PIDS"
detach() {
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$3" \
    > "$LOG/$2.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$2 gpu=$1 pid=$!"
}
FT="$PY -u native_reader_capacity_dynamic.py"
PRE="$PY -u native_reader_capacity_multiformat.py"
SEL="$PY -u native_reader_capacity_selector.py"
detach 7 ov-pre-static26-split-n40000-s283 \
  "$PRE static26 split multicopy --entities 40000 --seed 283 --stable 1000 && $FT fixed26 --start 1040 --entities 40000 --fmt multicopy --seed 283 --steps 12000 --lr 3e-4 > $LOG/ov-ft-fixed26-n40000-s283-ref-lr3e-4.log 2>&1"
detach 7 ov-pre-full36-split-n40000-s283 \
  "$PRE full36 split multicopy --entities 40000 --seed 283 --stable 1000 && $FT fixed36 --start 1040 --entities 40000 --fmt multicopy --seed 283 --steps 12000 --lr 3e-4 --recipe36 split > $LOG/ov-ft-fixed36-n40000-s283-split-lr3e-4.log 2>&1 && $FT dynamic --start 1040 --entities 40000 --fmt multicopy --seed 283 --steps 12000 --lr 3e-4 --recipe36 split > $LOG/ov-ft-dynamic-n40000-s283-split-lr3e-4.log 2>&1 && $SEL $CAP/d192-n40000-s283/report-dynamic-fmt-multicopy/dynamic-from-e1040-lr0.0003-s12000-srcsplit --entities 40000 --fmt multicopy --seed 283 --recipe36 split > $LOG/ov-sel-n40000-s283-split-lr3e-4.log 2>&1"
