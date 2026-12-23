"""Launch order experiments with a separate XLA policy for evaluation.

The existing order modules are hashed into their checkpoint directories.
Keep their implementation intact so interrupted experiments can resume.
"""

import argparse
from functools import wraps
from importlib import import_module
from inspect import unwrap
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=("orders", "recombine", "joint_compatibility",
                                           "h19_transfer", "adaptation_trials", "four_order_h20", "c_swap", "c_intervention"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    import jax
    from . import order_runner

    original_evaluate = order_runner.evaluate

    @wraps(original_evaluate)
    def evaluate_without_autotune(*args, **kwargs):
        evaluator = original_evaluate(*args, **kwargs)
        if jax.default_backend() != "gpu":
            return evaluator
        # Recompile the same outer rollout function, with its existing closure,
        # episode count and RNG. Training update JITs keep their default options.
        return jax.jit(unwrap(evaluator), compiler_options={"xla_gpu_autotune_level": 0})

    order_runner.evaluate = evaluate_without_autotune
    sys.argv = [f"coordlab.{args.module}", *args.arguments]
    print("[XLA] GPU evaluation autotune disabled; training uses process defaults", flush=True)
    try:
        import_module(f"coordlab.{args.module}").main()
    finally:
        order_runner.evaluate = original_evaluate


if __name__ == "__main__":
    main()
