#!/usr/bin/env bash
# Explicit verbs only. plan/report use pure Python + NumPy.
set -euo pipefail
cd "$(dirname "$0")/.."

run_order_study() {
    local seed=$1
    bash scripts/mpe.sh continue --seed "$seed" --updates 1024 \
        --targets 1002 1000 1003 1001 --out results/mpe_order_first_1002
    bash scripts/mpe.sh continue --seed "$seed" --updates 1024 \
        --targets 1001 1000 1002 1003 --out results/mpe_order_swap_prefix
    bash scripts/mpe.sh navigation --seed "$seed" --updates 512
}

mode="${1:-}"
case "$mode" in
    plan|report)
        exec python -u -m coordlab.mpe_acceptance "$@"
        ;;
    paired-plan)
        shift
        exec python -u -m coordlab.spread_pair_study plan "$@"
        ;;
    order-study)
        : "${GPU:?Choose a physical GPU index explicitly}"
        [[ $# -eq 1 ]] || { echo 'Usage: GPU=N bash scripts/mpe.sh order-study' >&2; exit 2; }
        run_order_study 0
        ;;
    multi-seed)
        : "${GPU:?Choose a physical GPU index explicitly}"
        [[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'Choose one numeric GPU index' >&2; exit 2; }
        shift
        (( $# > 0 )) || { echo 'Usage: GPU=N bash scripts/mpe.sh multi-seed SEED [SEED ...]' >&2; exit 2; }
        for seed in "$@"; do
            [[ "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( seed <= 4294967295 )) || {
                echo "Bad seed: $seed" >&2; exit 2;
            }
        done
        mkdir -p results
        exec 8>>results/mpe_multi_seed.lock
        flock -n 8 || { echo 'The MPE multi-seed queue is already running.' >&2; exit 1; }
        total=$#
        position=0
        start=$SECONDS
        for seed in "$@"; do
            position=$((position + 1))
            printf '[multi-seed %d/%d] seed=%s | historical training through H20 | %s\n' "$position" "$total" "$seed" "$(date -Is)"
            bash scripts/mpe_sl.sh anchor "$seed"
            printf '[multi-seed %d/%d] seed=%s | original H21-H24 sequence | %s\n' "$position" "$total" "$seed" "$(date -Is)"
            bash scripts/mpe.sh continue --seed "$seed" --updates 1024
            printf '[multi-seed %d/%d] seed=%s | two alternative orders and navigation | %s\n' "$position" "$total" "$seed" "$(date -Is)"
            run_order_study "$seed"
            printf '[multi-seed %d/%d] seed=%s completed | %s\n' "$position" "$total" "$seed" "$(date -Is)"
        done
        elapsed=$((SECONDS - start))
        printf '[finished multi-seed] %d seeds | elapsed %dh %02dm %02ds\n' "$total" "$((elapsed / 3600))" "$((elapsed / 60 % 60))" "$((elapsed % 60))"
        ;;
    run|sequence|continue|replay|pilot|all|navigation|paired-accept|paired-compare|paired-extend|r-h20)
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
        elif [[ "$mode" == navigation ]]; then
            python -u -m coordlab.navigation_mpe "$@" 2>&1 | tee "$log"
        elif [[ "$mode" == paired-accept || "$mode" == paired-compare ]]; then
            python -u -m coordlab.spread_pair_study "${mode#paired-}" --require-gpu "$@" 2>&1 | tee "$log"
        elif [[ "$mode" == paired-extend || "$mode" == r-h20 ]]; then
            python -u -m coordlab.pair_followup "$mode" "$@" 2>&1 | tee "$log"
        else
            python -u -m coordlab.mpe_pilot "$mode" "$@" 2>&1 | tee "$log"
        fi
        ;;
    *)
        echo 'Usage: bash scripts/mpe.sh plan|report|paired-plan ... or GPU=N bash scripts/mpe.sh run|sequence|continue|replay|pilot|all|order-study|multi-seed|navigation|paired-accept|paired-compare|paired-extend|r-h20 ...' >&2
        exit 2
        ;;
esac
