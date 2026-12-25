#!/usr/bin/env bash
# Paired historical training and acceptance. For each seed, L first, S second.
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-}"
case "$mode" in
    plan|run|report|anchor) shift ;;
    *) echo 'Usage: [GPU=N] bash scripts/mpe_sl.sh plan|run|report|anchor [seed ...]' >&2; exit 2 ;;
esac
if (( $# == 0 )); then set -- 0; fi
for seed in "$@"; do
    [[ "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] && (( seed <= 4294967295 )) || {
        echo "Bad seed: $seed" >&2; exit 2;
    }
done
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1
root=results/mpe_sl_1224
if [[ "$mode" == run || "$mode" == anchor ]]; then
    : "${GPU:?Set GPU to a physical index}"
    mkdir -p "$root"
    exec 9>>"$root/queue.lock"
    flock -n 9 || { echo 'Cannot lock this queue. Check whether it is running.' >&2; exit 1; }
    if [[ "$mode" == run ]]; then
        python -B -m unittest tests.test_mpe_acceptance -v
    fi
fi
args=(--common-map 300 --targets 1000 1001 1002 1003 --anchor-updates 256
      --updates 512 --scratch-updates 512 --envs 128 --episodes 144
      --eval-every 4 --log-every 16 --peer-repeats 24)
verb=$mode
if [[ "$mode" == anchor ]]; then
    verb=run
    args+=(--anchor-only)
fi
printf '[queue] %s | L then S | seeds %s | ETA per group in hours\n' "$mode" "$*"
for seed in "$@"; do
    for history in L S; do
        printf '[queue] %s seed=%s history=%s %s\n' "$mode" "$seed" "$history" "$(date -Is)"
        bash scripts/mpe.sh "$verb" --history "$history" --seed "$seed" \
            --out "$root/$history" "${args[@]}"
    done
done
printf '[queue] finished %s | seeds %s | %s\n' "$mode" "$*" "$(date -Is)"
