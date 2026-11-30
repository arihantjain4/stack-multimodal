"""Differential expression the metrics read: log2 fold change and BH FDR from a Mann-Whitney test."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import mannwhitneyu


def benjamini_hochberg(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(pvalues, kind="mergesort")
    ranked = pvalues[order]
    n = ranked.size
    qvalues = ranked * n / np.arange(1, n + 1)
    qvalues = np.minimum.accumulate(qvalues[::-1])[::-1]
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(qvalues, 0.0, 1.0)
    return out


def compare_groups(treated: np.ndarray, control: np.ndarray, pseudocount: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-gene log2 fold change and FDR. Rows are cells, columns are genes."""
    treated_mean = treated.mean(axis=0)
    control_mean = control.mean(axis=0)
    fold_change = np.log2(treated_mean + pseudocount) - np.log2(control_mean + pseudocount)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        pvalues = mannwhitneyu(treated, control, axis=0, alternative="two-sided", method="asymptotic").pvalue
    pvalues = np.where(np.isfinite(pvalues), pvalues, 1.0)
    return fold_change.astype(np.float64), benjamini_hochberg(pvalues)


def expression_delta(treated: np.ndarray, control: np.ndarray) -> np.ndarray:
    return np.log1p(treated).mean(axis=0) - np.log1p(control).mean(axis=0)
