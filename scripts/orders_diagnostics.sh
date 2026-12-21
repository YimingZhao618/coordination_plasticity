#!/usr/bin/env bash
# GPU=1 WAIT_FOR_SWITCH=1 bash scripts/orders_diagnostics.sh RESULT_ROOT short 0 1 2
set -euo pipefail
cd "$(dirname "$0")/.."
root=${1:?Specify the existing team3 result directory}
shift
history=${1:-short}
if (( $# )); then shift; fi
seeds=("$@")
if (( ${#seeds[@]} == 0 )); then seeds=(0 1 2); fi
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset LD_LIBRARY_PATH
mkdir -p logs
log="logs/orders_diagnostics_gpu${CUDA_VISIBLE_DEVICES}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log $log"

run_diagnostics() {
    while true; do
        pending=()
        for seed in "${seeds[@]}"; do
            for task in alpha beta; do
                if [[ ! -f "$root/seed$seed/${history}_$task/switch_complete.json" ]]; then
                    pending+=("seed$seed/${history}_$task")
                fi
            done
        done
        if (( ${#pending[@]} == 0 )); then break; fi
        echo "Pending training blocks: ${pending[*]}"
        if [[ "${WAIT_FOR_SWITCH:-0}" != 1 ]]; then
            echo "Run again once training is complete, or set WAIT_FOR_SWITCH=1."
            return 1
        fi
        sleep 60
    done
    python -m coordlab.safe_eval recombine --root "$root" --history "$history" \
        --seeds "${seeds[@]}" --task both --require-gpu
    python -m coordlab.safe_eval joint_compatibility --root "$root" --history "$history" \
        --seeds "${seeds[@]}" --task both --require-gpu
    local history_args=()
    if [[ "$history" == H20_* ]]; then
        history_args=(--history short repeat "$history")
    fi
    python -m coordlab.history_comparison --root "$root" --seeds "${seeds[@]}" --task both \
        --behavior "${history_args[@]}"
}

run_diagnostics 2>&1 | tee "$log"
