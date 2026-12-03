"""Run the benchmark and compare saved runs."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import anndata as ad
import numpy as np
import yaml
from scipy import sparse

from .de import compare_groups, expression_delta
from .metrics import discrimination_score, pearson_delta, profile_shift, score_perturbations
from .model import checkpoint_path, genelist_path, load_genes, load_model, predict, read_model_config, window_split
from .sciplex import load_cohort

ZONE = ZoneInfo("America/New_York")
HEADLINE = (
    "pearson_delta_mean",
    "discrimination_mean",
    "spearman_lfc_sig_mean",
    "pr_auc_mean",
    "de_overlap_mean",
    "de_spearman_sig",
)


def _root() -> Path:
    return Path(__file__).resolve().parent


def load_config(path: str | None = None) -> dict:
    config_path = Path(path) if path else _root() / "config.yaml"
    with config_path.open() as handle:
        cfg = yaml.safe_load(handle)
    ratios = [float(value) for value in cfg["stack"]["context_ratios"]]
    if len(ratios) < 1 or len(set(ratios)) != len(ratios):
        raise ValueError("context_ratios needs at least one distinct value")
    cfg["stack"]["context_ratios"] = ratios
    cfg["stack"]["prompt_ratio"] = float(cfg["stack"]["prompt_ratio"])
    return cfg


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def _mean_profile(counts: np.ndarray) -> np.ndarray:
    return np.log1p(counts).mean(axis=0)


def _library(counts: np.ndarray) -> float:
    return float(np.median(counts.sum(axis=1)))


def _effects(counts: np.ndarray, reference: np.ndarray, pseudocount: float):
    delta = expression_delta(counts, reference)
    fold_change, fdr = compare_groups(counts, reference, pseudocount)
    return delta, fold_change, fdr, _mean_profile(counts)


def _stack(rows: list[np.ndarray]) -> np.ndarray:
    return np.vstack(rows)


def _score(names, real, pred, fdr_threshold, overlap_k):
    return score_perturbations(
        names,
        real["delta"],
        _stack(pred["delta"]),
        real["lfc"],
        real["fdr"],
        _stack(pred["lfc"]),
        _stack(pred["fdr"]),
        fdr_threshold,
        overlap_k,
    )


def _attach_shift(scored: dict, matched: list[np.ndarray], other: list[np.ndarray]) -> dict:
    shifts = [profile_shift(left, right) for left, right in zip(matched, other, strict=True)]
    for row, shift in zip(scored["per_perturbation"], shifts, strict=True):
        row["profile_shift"] = shift
    scored["profile_shift"] = float(np.mean(shifts))
    return scored


def _other_perturbation_baseline(real_deltas: np.ndarray) -> dict:
    predicted = np.zeros_like(real_deltas)
    others = np.ones(real_deltas.shape[0], dtype=bool)
    for index in range(real_deltas.shape[0]):
        others[index] = False
        predicted[index] = real_deltas[others].mean(axis=0)
        others[index] = True
    pearson = pearson_delta(real_deltas, predicted)
    discrimination = discrimination_score(real_deltas, predicted)
    return {
        "pearson_delta_mean": float(np.mean(pearson)),
        "discrimination_mean": float(np.mean(discrimination)),
        "per_perturbation": [
            {"pearson_delta": float(pearson[index]), "discrimination": float(discrimination[index])}
            for index in range(pearson.shape[0])
        ],
    }


def _existing_generations(cfg: dict) -> list[dict]:
    reports = []
    for item in cfg.get("existing_generations") or []:
        directory = (_root() / item["directory"]).resolve()
        name = item["name"]
        files = sorted(directory.glob("*.h5ad")) if directory.is_dir() else []
        if len(files) < 2:
            reports.append({"name": name, "skipped": "fewer than two generation files"})
            continue
        loaded = [(path, ad.read_h5ad(path)) for path in files]
        indexes = [tuple(adata.obs_names) for _, adata in loaded]
        if any(index != indexes[0] for index in indexes):
            reports.append({"name": name, "skipped": "cell indexes differ"})
            continue
        profiles = []
        for _, adata in loaded:
            matrix = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
            profiles.append(np.log1p(matrix).mean(axis=0))
        pairwise = {}
        shifts = []
        for left in range(len(profiles)):
            for right in range(left + 1, len(profiles)):
                shift = profile_shift(profiles[left], profiles[right])
                pairwise[f"{loaded[left][0].stem}__{loaded[right][0].stem}"] = shift
                shifts.append(shift)
        reports.append({
            "name": name,
            "files": [path.name for path, _ in loaded],
            "n_cells": int(loaded[0][1].n_obs),
            "mean_profile_shift": float(np.mean(shifts)),
            "pairwise_profile_shift": pairwise,
        })
    return reports


def _predict_named(model, label, context, query, genes, genelist, stack_cfg, seed, negatives: list[int]):
    started = time.perf_counter()
    print(f"predict {label} context={context.shape[0]} query={query.shape[0]}", flush=True)
    call_cfg = dict(stack_cfg)
    counts, negative = predict(model, context, query, genes, genelist, call_cfg, seed)
    negatives.append(negative)
    print(f"done {label} {time.perf_counter() - started:.1f}s", flush=True)
    return counts


def run(config_path: str | None = None) -> dict:
    """Score STACK on sci-Plex and write one results file. Returns that result."""
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config(config_path)
    stack_cfg = cfg["stack"]
    metrics_cfg = cfg["metrics"]
    pseudocount = float(metrics_cfg["pseudocount"])
    fdr_threshold = float(metrics_cfg["fdr_threshold"])
    overlap_k = metrics_cfg["de_overlap_k"]
    overlap_k = None if overlap_k is None else int(overlap_k)

    checkpoint = checkpoint_path(cfg)
    genelist = genelist_path(cfg)
    if not checkpoint.exists() or not genelist.exists():
        raise FileNotFoundError(f"Expected the STACK checkpoint and gene list in {checkpoint.parent}")
    model_config = read_model_config(checkpoint)
    genes = load_genes(genelist)
    n_cells = int(model_config["n_cells"])
    if len(genes) != int(model_config["n_genes"]):
        raise RuntimeError("Gene list length does not match the checkpoint")

    splits = []
    for ratio in stack_cfg["context_ratios"]:
        n_context, n_query = window_split(n_cells, stack_cfg["prompt_ratio"], ratio)
        splits.append({"context_ratio": ratio, "n_context": n_context, "n_query": n_query})
    headline = splits[-1]
    n_context = max(item["n_context"] for item in splits)
    n_query = max(item["n_query"] for item in splits)
    n_truth = headline["n_query"]

    generator = np.random.default_rng(int(stack_cfg["random_seed"]))
    cohort = load_cohort(cfg, genes, n_context, n_query, n_truth, generator)
    names = list(cohort["info"]["perturbations"])
    query = cohort["query"]
    if float(np.median(query.sum(axis=1))) <= 0:
        raise RuntimeError("Query cells have no counts on the model genes")
    reference = query
    real = {"delta": [], "lfc": [], "fdr": []}
    for name in names:
        delta, fold_change, fdr, _profile = _effects(cohort["perturbations"][name]["truth"], reference, pseudocount)
        real["delta"].append(delta)
        real["lfc"].append(fold_change)
        real["fdr"].append(fdr)
        print(f"real DE {name}", flush=True)
    real = {key: _stack(rows) for key, rows in real.items()}

    print("loading STACK", flush=True)
    model = load_model(cfg)
    if int(model.n_cells) != n_cells:
        raise RuntimeError("Loaded model window does not match the checkpoint")

    negatives: list[int] = []
    seed = int(stack_cfg["random_seed"])
    by_ratio = []
    matched_profiles = None
    for split in splits:
        call = dict(stack_cfg)
        call["context_ratio"] = split["context_ratio"]
        pred = {"delta": [], "lfc": [], "fdr": []}
        profiles = []
        for name in names:
            counts = _predict_named(
                model,
                f"{name} ratio={split['context_ratio']}",
                cohort["perturbations"][name]["context"][: split["n_context"]],
                query[: split["n_query"]],
                genes,
                genelist,
                call,
                seed,
                negatives,
            )
            delta, fold_change, fdr, profile = _effects(counts, reference, pseudocount)
            pred["delta"].append(delta)
            pred["lfc"].append(fold_change)
            pred["fdr"].append(fdr)
            profiles.append(profile)
        scored = _score(names, real, pred, fdr_threshold, overlap_k)
        scored.update(split)
        by_ratio.append(scored)
        if split is headline:
            matched_profiles = profiles

    def _condition(label, contexts, queries, condition_seed):
        call = dict(stack_cfg)
        call["context_ratio"] = headline["context_ratio"]
        pred = {"delta": [], "lfc": [], "fdr": []}
        profiles = []
        for name, context, query_rows in zip(names, contexts, queries, strict=True):
            counts = _predict_named(model, f"{name} {label}", context, query_rows, genes, genelist, call, condition_seed, negatives)
            delta, fold_change, fdr, profile = _effects(counts, reference, pseudocount)
            pred["delta"].append(delta)
            pred["lfc"].append(fold_change)
            pred["fdr"].append(fdr)
            profiles.append(profile)
        return _attach_shift(_score(names, real, pred, fdr_threshold, overlap_k), matched_profiles, profiles)

    query_headline = query[: headline["n_query"]]
    swapped_context = [cohort["perturbations"][names[(index + 1) % len(names)]]["context"][: headline["n_context"]] for index in range(len(names))]
    matched_context = [cohort["perturbations"][name]["context"][: headline["n_context"]] for name in names]
    removed_context = cohort["control_context"][: headline["n_context"]]
    removed_counts = _predict_named(
        model,
        "removed",
        removed_context,
        query_headline,
        genes,
        genelist,
        {**stack_cfg, "context_ratio": headline["context_ratio"]},
        seed,
        negatives,
    )
    removed_delta, removed_lfc, removed_fdr, removed_profile = _effects(removed_counts, reference, pseudocount)
    removed_pred = {
        "delta": [removed_delta] * len(names),
        "lfc": [removed_lfc] * len(names),
        "fdr": [removed_fdr] * len(names),
    }
    dependence = {
        "swapped": _condition("swapped", swapped_context, [query_headline] * len(names), seed),
        "shuffled": _condition("shuffled", matched_context, [query_headline] * len(names), int(stack_cfg["shuffle_seed"])),
        "removed": _attach_shift(
            _score(names, real, removed_pred, fdr_threshold, overlap_k),
            matched_profiles,
            [removed_profile] * len(names),
        ),
    }

    created = datetime.now(ZONE)
    result = {
        "created_at": created.isoformat(timespec="seconds"),
        "suite": "Rhaister state_metrics.py (State paper Fig. 2, Adduri et al. 2025)",
        "delta": "mean(log1p counts), treated minus the same control cells",
        "prediction": "one seeded negative-binomial draw per query cell from mode=predict",
        "model": {
            "repo_id": stack_cfg["repo_id"],
            "checkpoint": stack_cfg["checkpoint_name"],
            "n_cells": n_cells,
            "n_genes": len(genes),
            "device": str(next(model.parameters()).device),
        },
        "cohort": {
            **cohort["info"],
            "median_library": {
                "query": _library(query),
                "control_context": _library(cohort["control_context"]),
                "perturbations": {
                    name: {"context": _library(block["context"]), "truth": _library(block["truth"])}
                    for name, block in cohort["perturbations"].items()
                },
            },
        },
        "window": {
            "prompt_ratio": stack_cfg["prompt_ratio"],
            "splits": splits,
            "note": "A larger context_ratio uses more context cells and fewer query cells. The public window ties the two together.",
        },
        "perturbation": {key: by_ratio[-1][key] for key in (*HEADLINE, "per_perturbation")},
        "icl": [{key: row[key] for key in (*HEADLINE, "context_ratio", "n_context", "n_query", "per_perturbation")} for row in by_ratio],
        "icl_gain": by_ratio[-1]["pearson_delta_mean"] - by_ratio[0]["pearson_delta_mean"],
        "dependence": dependence,
        "baseline_other_perturbations": _other_perturbation_baseline(real["delta"]),
        "existing_generations": _existing_generations(cfg),
        "negative_prediction_entries": int(sum(negatives)),
    }
    results_dir = _root() / cfg["paths"]["results"]
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{created.strftime('%Y%m%dT%H%M%S%z')}.json"
    path.write_text(json.dumps(_jsonable(result), indent=2) + "\n")
    print(f"wrote {path}", flush=True)
    return result


def compare(config_path: str | None = None) -> list[dict]:
    """Print headline metrics for every saved run, oldest first."""
    cfg = load_config(config_path)
    paths = sorted((_root() / cfg["paths"]["results"]).glob("*.json"))
    rows = []
    for path in paths:
        payload = json.loads(path.read_text())
        perturbation = payload.get("perturbation", {})
        dependence = payload.get("dependence", {})
        baseline = payload.get("baseline_other_perturbations", {})
        row = {"run": payload.get("created_at", path.stem)}
        for key in HEADLINE:
            row[key] = perturbation.get(key)
        row["icl_gain"] = payload.get("icl_gain")
        for name in ("swapped", "shuffled", "removed"):
            row[f"{name}_shift"] = (dependence.get(name) or {}).get("profile_shift")
        row["baseline_pearson_delta"] = baseline.get("pearson_delta_mean")
        rows.append(row)
    if not rows:
        print("No saved runs.")
        return rows
    columns = list(rows[0])
    widths = {column: max(len(column), *(len(_format(row[column])) for row in rows)) for column in columns}
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(_format(row[column]).ljust(widths[column]) for column in columns))
    return rows


def _format(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    if value is None:
        return ""
    return str(value)
