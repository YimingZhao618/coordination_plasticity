#!/usr/bin/env bash
# Usage: GPU=3 bash scripts/orders.sh check|smoke|plan|run|report|transfer|adapt [options]
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-3}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset LD_LIBRARY_PATH
mode=${1:-check}
if (( $# )); then shift; fi
mkdir -p logs
log="logs/orders_${mode}_gpu${CUDA_VISIBLE_DEVICES}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log $log"

run_orders() {
    case "$mode" in
        check)
            for n in 2 3; do
                python -m coordlab.orders check --require-gpu --members "$n" "$@" || return $?
            done
            ;;
        smoke)
            python -m coordlab.safe_eval orders run --require-gpu --members 2 --task alpha \
                --switch --config configs/orders_rnn_smoke.json "$@" || return $?
            python -m coordlab.safe_eval orders run --require-gpu --members 3 --task alpha \
                --group L --switch --config configs/orders_rnn_smoke.json "$@" || return $?
            ;;
        run)
            python -m coordlab.safe_eval orders run --require-gpu "$@"
            ;;
        transfer)
            python -m coordlab.safe_eval h19_transfer "$@"
            ;;
        adapt)
            python -m coordlab.safe_eval adaptation_trials "$@"
            ;;
        plan|report)
            python -m coordlab.orders "$mode" "$@"
            ;;
        *)
            echo "Use check, smoke, plan, run, report, transfer or adapt" >&2
            return 2
            ;;
    esac
}
run_orders "$@" 2>&1 | tee "$log"
