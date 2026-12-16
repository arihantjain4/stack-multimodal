"""Turn one window into the count matrices the metrics score.

`sample` is the negative-binomial draw `mode=predict` returns.
`mean` is that distribution's mean. It is dense, so a cell-level rank test calls almost every gene.

`context_prior` is the observed context cells, wrapped to the query length. Zeros stay zeros,
so the differential-expression metrics see a real count matrix, and the mean log1p profile
is the context profile the split-half ceiling uses.

`context` is that same matrix after a per-gene tilt by the model's query-versus-context
composition ratio, raised to `context_beta`, then rescaled to each context cell's library.
Beta 0 is exactly `context_prior`.
"""

from __future__ import annotations

import numpy as np


def _wrap(counts: np.ndarray, n_query: int) -> np.ndarray:
    if counts.shape[0] == n_query:
        return counts
    return counts[np.arange(n_query) % counts.shape[0]]


def context_counts(px_query: np.ndarray, px_context: np.ndarray, context: np.ndarray, query: np.ndarray, beta: float) -> np.ndarray:
    counts = np.asarray(context, dtype=np.float64)
    if float(beta) != 0.0:
        library = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
        epsilon = 1.0 / float(np.median(library))
        ratio = (px_query.mean(axis=0) + epsilon) / (px_context.mean(axis=0) + epsilon)
        counts = counts * np.exp(float(beta) * np.log(ratio))
        counts *= library / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    return _wrap(counts, query.shape[0])


def matrices(window: dict, context: np.ndarray, query: np.ndarray, readouts: list[str], beta: float) -> dict[str, np.ndarray]:
    out = {}
    for name in readouts:
        if name == "sample":
            out[name] = window["sample"]
        elif name == "mean":
            out[name] = window["mean"]
        elif name == "context":
            out[name] = context_counts(window["px_query"], window["px_context"], context, query, beta)
        elif name == "context_prior":
            out[name] = context_counts(window["px_query"], window["px_context"], context, query, 0.0)
        else:
            raise ValueError(f"Unknown readout {name!r}")
    return out
