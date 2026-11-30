"""Benchmark STACK on perturbation prediction and on how much context changes the answer."""

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, str(os.cpu_count() or 1))

from .run import compare, run

__all__ = ["run", "compare"]
