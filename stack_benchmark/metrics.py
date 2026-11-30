"""The six perturbation metrics Rhaister reports from the State paper.

Matched to tahoebio/Rhaister `rhaister/state_metrics.py` (Adduri et al. 2025, Fig. 2):

- pearson_delta: row-wise Pearson of expression deltas (Fig. 2E)
- discrimination_score: 1 - L1-rank / N (Fig. 2D)
- spearman_lfc_sig: Spearman of log2 fold change on genes the real test calls significant (Fig. 2H)
- pr_auc: average precision for recovering those genes, scored by -log10 of the predicted FDR (Fig. 2F)
- de_overlap: fraction of the real top significant genes (by |log2 fold change|) also in the predicted top (Fig. 2I)
- de_spearman_sig: Spearman, across perturbations, of how many genes each calls significant (Fig. 2J)

Deltas here are mean(log1p counts), which is the scale STACK reconstructs.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def _pearson_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    numer = (left * right).sum(axis=1)
    denom = np.sqrt((left * left).sum(axis=1) * (right * right).sum(axis=1))
    denom = np.where(denom == 0, 1.0, denom)
    corr = numer / denom
    return np.where(np.isfinite(corr), corr, 0.0)


def pearson_delta(real_deltas: np.ndarray, pred_deltas: np.ndarray) -> np.ndarray:
    return _pearson_rows(real_deltas, pred_deltas)


def discrimination_score(real_deltas: np.ndarray, pred_deltas: np.ndarray) -> np.ndarray:
    n = real_deltas.shape[0]
    scores = np.empty(n)
    for index in range(n):
        distances = np.abs(real_deltas - pred_deltas[index]).sum(axis=1)
        order = np.argsort(distances)
        rank = int(np.flatnonzero(order == index)[0])
        scores[index] = 1.0 - rank / n
    return scores


def _ranked_significant(fold_change: np.ndarray, significant: np.ndarray) -> np.ndarray:
    genes = np.flatnonzero(significant)
    order = np.lexsort((genes, -np.abs(fold_change[genes])))
    return genes[order]


def _effect_size_spearman(real_counts: list[int], pred_counts: list[int]) -> float:
    """Rhaister drops perturbations with no real significant genes, and returns 1 when none have any."""
    real = np.asarray(real_counts, dtype=float)
    pred = np.asarray(pred_counts, dtype=float)
    keep = real > 0
    if not keep.any():
        return 1.0
    return _spearman(real[keep], pred[keep])


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.unique(left).size < 2 or np.unique(right).size < 2:
        return float("nan")
    from scipy.stats import spearmanr

    corr = spearmanr(left, right).statistic
    return float(corr) if np.isfinite(corr) else float("nan")


def _mean(values: list[float]) -> float:
    usable = [value for value in values if np.isfinite(value)]
    return float(np.mean(usable)) if usable else float("nan")


def score_perturbations(
    names: list[str],
    real_deltas: np.ndarray,
    pred_deltas: np.ndarray,
    real_lfc: np.ndarray,
    real_fdr: np.ndarray,
    pred_lfc: np.ndarray,
    pred_fdr: np.ndarray,
    fdr_threshold: float,
    overlap_k: int | None,
) -> dict:
    """Score one predicted delta and DE table per perturbation. Rows align with `names`."""
    pearson = pearson_delta(real_deltas, pred_deltas)
    discrimination = discrimination_score(real_deltas, pred_deltas)
    per_pert = []
    lfc_corrs = []
    aucs = []
    overlaps = []
    real_counts = []
    pred_counts = []
    for index, name in enumerate(names):
        real_sig = real_fdr[index] < fdr_threshold
        pred_sig = pred_fdr[index] < fdr_threshold
        real_genes = _ranked_significant(real_lfc[index], real_sig)
        pred_genes = _ranked_significant(pred_lfc[index], pred_sig)
        k = real_genes.size if overlap_k is None else min(overlap_k, real_genes.size)
        overlap = float(np.intersect1d(real_genes[:k], pred_genes[:k]).size / k) if k else 0.0
        lfc_corr = _spearman(real_lfc[index][real_sig], pred_lfc[index][real_sig]) if real_sig.any() else float("nan")
        if real_sig.any() and not real_sig.all():
            auc = float(average_precision_score(real_sig.astype(np.float32), -np.log10(np.clip(pred_fdr[index], 1e-10, 1.0))))
        else:
            auc = float("nan")
        real_counts.append(int(real_sig.sum()))
        pred_counts.append(int(pred_sig.sum()))
        lfc_corrs.append(lfc_corr)
        aucs.append(auc)
        overlaps.append(overlap)
        per_pert.append({
            "perturbation": name,
            "pearson_delta": float(pearson[index]),
            "discrimination": float(discrimination[index]),
            "spearman_lfc_sig": lfc_corr,
            "pr_auc": auc,
            "de_overlap": overlap,
            "n_significant_real": int(real_sig.sum()),
            "n_significant_pred": int(pred_sig.sum()),
        })
    return {
        "pearson_delta_mean": float(np.mean(pearson)),
        "discrimination_mean": float(np.mean(discrimination)),
        "spearman_lfc_sig_mean": _mean(lfc_corrs),
        "pr_auc_mean": _mean(aucs),
        "de_overlap_mean": float(np.mean(overlaps)),
        "de_spearman_sig": _effect_size_spearman(real_counts, pred_counts),
        "per_perturbation": per_pert,
    }


def profile_shift(left: np.ndarray, right: np.ndarray) -> float:
    """1 - cosine of two mean log1p profiles. 0 means the outputs match."""
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0:
        return 1.0
    return float(1.0 - np.dot(left, right) / denom)
