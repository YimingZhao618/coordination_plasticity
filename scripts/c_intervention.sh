#!/usr/bin/env bash
# Usage: GPU=1 bash scripts/c_intervention.sh beta [results/c_intervention]
set -euo pipefail
cd "$(dirname "$0")/.."
old=${1:-beta}
out=${2:-results/c_intervention}
root=${ORDER_ROOT:-results/orders/v2_orders_rnn_e936ce3fafd6/team3_c7eb201ad523}
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to the chosen physical GPU}"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONUNBUFFERED=1
unset LD_LIBRARY_PATH
python -m coordlab.safe_eval c_intervention --task "$old" --root "$root" --reward decay --audit-only
python -m coordlab.safe_eval c_swap --task "$old" --root "$root" --out "${out}_swaps"
for reward in decay hold; do
  python -m coordlab.safe_eval c_intervention --task "$old" --root "$root" --out "$out" --reward "$reward"
  for route in AB ABC C; do
    for at in 228 304 457; do
      python -m coordlab.safe_eval c_swap --task "$old" --root "$root" --out "${out}_swaps" \
        --intervention "$out" --reward "$reward" --route "$route" --mark 114 --at "$at"
    done
  done
done
