#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-2}"
export PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset LD_LIBRARY_PATH
mode="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
mkdir -p logs
file="logs/${mode}_gpu${CUDA_VISIBLE_DEVICES}_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Log $file"
case "$mode" in
  check)
    python -m unittest discover -s tests -v 2>&1 | tee "$file"
    python -m coordlab check --require-gpu "$@" 2>&1 | tee -a "$file"
    ;;
  smoke)
    python -m coordlab run --config configs/v2_smoke.json --require-gpu "$@" 2>&1 | tee "$file"
    python -m coordlab report --config configs/v2_smoke.json "$@" 2>&1 | tee -a "$file"
    ;;
  run|calibrate)
    python -m coordlab "$mode" --require-gpu "$@" 2>&1 | tee "$file"
    ;;
  plan|report)
    python -m coordlab "$mode" "$@" 2>&1 | tee "$file"
    ;;
  *)
    echo "Usage: GPU=2 bash scripts/server.sh check|plan|smoke|run|report|calibrate [--seeds 0 1 2]" >&2
    exit 2
    ;;
esac
