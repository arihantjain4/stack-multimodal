"""python -m stack_benchmark run | compare | train"""

from __future__ import annotations

import argparse

from .cpu import dry_run, train
from .run import compare, load_config, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark STACK, compare saved runs, or train a CPU adapter.")
    parser.add_argument("command", choices=("run", "compare", "train"))
    parser.add_argument("--config", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()
    if args.command == "run":
        run(args.config)
    elif args.command == "compare":
        compare(args.config)
    elif args.dry_run or args.steps is None:
        dry_run(load_config(args.config))
    else:
        train(load_config(args.config), args.steps)


if __name__ == "__main__":
    main()
