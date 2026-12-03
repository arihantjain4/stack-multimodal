"""python -m stack_benchmark run | compare"""

from __future__ import annotations

import argparse

from .run import compare, run


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark STACK and compare saved runs.")
    parser.add_argument("command", choices=("run", "compare"))
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    if args.command == "run":
        run(args.config)
    else:
        compare(args.config)


if __name__ == "__main__":
    main()
