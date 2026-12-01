#!/usr/bin/env bash
# 8-hour batch (all GPUs, several jobs per GPU). Large outputs live on /srv via symlinks
# (/data had 8.9 GB free at launch).
#
# A. 12.8 Mbit (40,000 entities) multicopy pre-training, WSD stable to 1000, anneal 1000->1040.
#    Seeds 147, 211 x {static26/split, full36/split, full36/ref}. Each pipeline continues with report
#    fine-tunes (12,000 steps, LR 3e-4) on the annealed weights and, for dynamic, the layer-18 selector.
# B. 3.2 Mbit multicopy, seeds 147/211: LR 3e-4 12,000-step fine-tunes (pair with the running 1e-3 ones),
#    then the selector on each dynamic run (1e-3 runs included, after they finish).
# C. 3.2 Mbit multicopy seed 283: pre-training (static26/split, full36/ref) then 12,000-step fine-tunes at
#    LR 3e-4, and the selector, on GPU 7 (5.8 GB free next to another user's idle process).
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
PY=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
LOG=results/native-reader/capacity/logs
PIDS=$LOG/overnight.pids
: > "$PIDS"
CAP=results/native-reader/capacity
detach() {  # gpu name command-string
  CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 setsid nohup bash -c "$3" \
    > "$LOG/$2.log" 2>&1 < /dev/null &
  echo "$!" >> "$PIDS"; echo "$2 gpu=$1 pid=$!"
}
ft() {  # arm entities seed lr recipe36 start -> command (logs to its own file)
  echo "$PY -u native_reader_capacity_dynamic.py $1 --start $6 --entities $2 --fmt multicopy --seed $3 --steps 12000 --lr $4 --recipe36 $5 > $LOG/ov-ft-$1-n$2-s$3-$5-lr$4.log 2>&1"
}
sel() {  # entities seed lr recipe36 start
  local suffix="-s12000"; [ "$4" != ref ] && suffix="$suffix-src$4"
  local lrtag; lrtag=$($PY -c "print(f'{float(\"$3\"):g}')")
  echo "$PY -u native_reader_capacity_selector.py $CAP/d192-n$1-s$2/report-dynamic-fmt-multicopy/dynamic-from-e$5-lr$lrtag$suffix --entities $1 --fmt multicopy --seed $2 --recipe36 $4 > $LOG/ov-sel-n$1-s$2-$4-lr$3.log 2>&1"
}
pre() {  # arm recipe entities seed stable
  echo "$PY -u native_reader_capacity_multiformat.py $1 $2 multicopy --entities $3 --seed $4 --stable $5"
}

# A. 12.8 Mbit
gpu_of=([147]="0 1 2" [211]="3 4 6")
for seed in 147 211; do
  read -r g26 g36s g36r <<< "${gpu_of[$seed]}"
  detach "$g26" "ov-pre-static26-split-n40000-s$seed" "$(pre static26 split 40000 $seed 1000) && $(ft fixed26 40000 $seed 3e-4 ref 1040)"
  detach "$g36s" "ov-pre-full36-split-n40000-s$seed" "$(pre full36 split 40000 $seed 1000) && $(ft fixed36 40000 $seed 3e-4 split 1040) && $(ft dynamic 40000 $seed 3e-4 split 1040) && $(sel 40000 $seed 3e-4 split 1040)"
  detach "$g36r" "ov-pre-full36-ref-n40000-s$seed" "$(pre full36 ref 40000 $seed 1000) && $(ft fixed36 40000 $seed 3e-4 ref 1040) && $(ft dynamic 40000 $seed 3e-4 ref 1040) && $(sel 40000 $seed 3e-4 ref 1040)"
done

# B. 3.2 Mbit seeds 147/211 at LR 3e-4, then selectors (also on the running 1e-3 dynamic runs).
for seed in 147 211; do
  read -r g26 g36s g36r <<< "${gpu_of[$seed]}"
  detach "$g26" "ov-ft32-fixed26-s$seed" "$(ft fixed26 10000 $seed 3e-4 ref 640)"
  detach "$g36s" "ov-ft32-fixed36-s$seed" "$(ft fixed36 10000 $seed 3e-4 ref 640)"
  detach "$g36r" "ov-ft32-dynamic-s$seed" "$(ft dynamic 10000 $seed 3e-4 ref 640) && $(sel 10000 $seed 3e-4 ref 640)"
  done1e3=$CAP/d192-n10000-s$seed/report-dynamic-fmt-multicopy/dynamic-from-e640-lr0.001-s12000/done.json
  detach 5 "ov-sel32-lr1e-3-s$seed" "while ! test -f $done1e3; do sleep 30; done; $(sel 10000 $seed 1e-3 ref 640)"
done

# C. 3.2 Mbit seed 283, one job at a time (GPU 7 ran out of memory next to the other process; moved to GPU 5).
detach 5 "ov-s283" "$(pre static26 split 10000 283 600) && $(pre full36 ref 10000 283 600) && $(ft fixed26 10000 283 3e-4 ref 640) && $(ft fixed36 10000 283 3e-4 ref 640) && $(ft dynamic 10000 283 3e-4 ref 640) && $(sel 10000 283 3e-4 ref 640)"
