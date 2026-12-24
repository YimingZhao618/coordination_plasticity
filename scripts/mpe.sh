#!/usr/bin/env bash
# Explicit verbs only. plan/report use pure Python + NumPy.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-}"
case "$mode" in
    plan|report)
        exec python -u -m coordlab.mpe_acceptance "$@"
        ;;
    run|sequence|continue|replay|pilot|all)
        : "${GPU:?Choose a physical GPU index explicitly}"
        [[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'Choose one numeric GPU index' >&2; exit 2; }
        shift
        export CUDA_VISIBLE_DEVICES="$GPU"
        export XLA_PYTHON_CLIENT_PREALLOCATE=false
        unset LD_LIBRARY_PATH
        mkdir -p logs
        log="logs/mpe_${mode}_gpu${GPU}_$(date +%Y%m%d_%H%M%S)_$$.log"
        echo "Log $log"
        if [[ "$mode" == run ]]; then
            python -u -m coordlab.mpe_acceptance run --require-gpu "$@" 2>&1 | tee "$log"
        elif [[ "$mode" == sequence ]]; then
            python -u -m coordlab.mpe_sequence --require-gpu "$@" 2>&1 | tee "$log"
        elif [[ "$mode" == continue ]]; then
            python -u -m coordlab.continuous_mpe "$@" 2>&1 | tee "$log"
        else
            python -u -m coordlab.mpe_pilot "$mode" "$@" 2>&1 | tee "$log"
        fi
        ;;
    *)
        echo 'Usage: bash scripts/mpe.sh plan|report ... or GPU=N bash scripts/mpe.sh run|sequence|continue|replay|pilot|all ...' >&2
        exit 2
        ;;
esac
