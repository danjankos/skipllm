#!/usr/bin/env bash
# Run on dd. Each lane has exclusive use of the listed DiamondHill ROCm devices.
set -euo pipefail
devices=$1
shift
[[ $devices =~ ^[0-7](,[0-7])*$ ]]
IFS=, read -ra gpu_ids <<< "$devices"
remote_root=/media/PM4500/skipllm
study=results/front-three
for arm in "$@"; do
    mode=fixed
    case "$arm" in
        full|old-29)
            run=results/math-budget/late6/step-3072
            if [[ $arm == full ]]; then mode=full; fi
            ;;
        late6-gold|late6-mixed|front-sliding-mixed|back-sliding-mixed|front-cycle-mixed|front-single-mixed)
            run=$study/$arm
            while [[ ! -s $run/training.json ]]; do
                if ! tmux has-session -t "skipllm-$arm" 2>/dev/null; then
                    [[ -s $run/training.json ]] || { echo "Training stopped before export for $arm" >&2; exit 1; }
                fi
                sleep 15
            done
            rsync -aR "$run"/{registration.json,student.safetensors,training.json} "DiamondHill:$remote_root/"
            ;;
        *) echo "Unknown study arm: $arm" >&2; exit 2 ;;
    esac
    for format in worked answer-only; do
        target=$study/$arm-$format.json
        if [[ $format == worked ]]; then
            extra="--question-ids $study/question-ids.json --max-new-tokens 1024"
        else
            extra="--answer-only --max-new-tokens 48"
        fi
        if ! ssh -o BatchMode=yes DiamondHill "test -s '$remote_root/$target'"; then
            echo "Evaluating $arm $format on ROCm $devices"
            ssh -o BatchMode=yes DiamondHill "cd '$remote_root' && ROCR_VISIBLE_DEVICES=$devices PYTHONPATH='$remote_root/.python-libs' OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 GLOO_SOCKET_IFNAME=lo /home/pc/anaconda3/envs/alse/bin/torchrun --standalone --nproc_per_node=${#gpu_ids[@]} check_trained_decode.py '$run' --mode $mode --model models/gemma-4-E2B-it --gsm8k data/benchmarks/gsm8k/gsm8k-test.arrow $extra --output '$target'"
        fi
        rsync -a "DiamondHill:$remote_root/$target" "$study/"
    done
done
