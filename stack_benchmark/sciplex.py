"""Load a real sci-Plex cohort: one cell line, one dose, its control, and the largest perturbations."""

from __future__ import annotations

import gzip
import json
import subprocess
import urllib.request
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd


def _root() -> Path:
    return Path(__file__).resolve().parent


def _path(cfg: dict, key: str) -> Path:
    target = _root() / cfg["paths"][key]
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_inputs(cfg: dict) -> tuple[Path, Path]:
    screen = cfg["sciplex"]
    data = _path(cfg, "data")
    h5ad = data / screen["h5ad_name"]
    if not h5ad.exists():
        article = screen["figshare_article_id"]
        with urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{article}", timeout=60) as response:
            payload = json.load(response)
        matches = [item for item in payload.get("files", []) if item.get("name") == screen["h5ad_name"]]
        if len(matches) != 1:
            raise RuntimeError(f"Figshare article {article} does not list {screen['h5ad_name']}")
        partial = h5ad.with_suffix(h5ad.suffix + ".partial")
        subprocess.run(
            ["curl", "-fL", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", str(partial), matches[0]["download_url"]],
            check=True,
        )
        partial.replace(h5ad)
    annotation = data / screen["gene_annotation_name"]
    if not annotation.exists():
        partial = annotation.with_suffix(annotation.suffix + ".partial")
        subprocess.run(
            ["curl", "-fL", "--retry", "5", "--retry-all-errors", "-o", str(partial), screen["gene_annotation_url"]],
            check=True,
        )
        partial.replace(annotation)
    return h5ad, annotation


def load_symbols(annotation: Path, ensembl: pd.Series) -> list[str | None]:
    """Map matrix columns to symbols.

    The h5ad var table stores the annotation header as an extra first row, so
    matrix column 0 has no gene and column i+1 is annotation gene i.
    """
    ids: list[str] = []
    symbols: list[str] = []
    with gzip.open(annotation, "rt") as handle:
        header = handle.readline()
        if "gene_short_name" not in header:
            raise RuntimeError(f"Unexpected gene annotation header: {header!r}")
        for line in handle:
            ensembl_id, symbol = line.rstrip("\n").split(None, 1)
            ids.append(ensembl_id.split(".", 1)[0])
            symbols.append(symbol)
    observed = ensembl.astype(str).to_numpy()
    if observed.shape[0] != len(ids) + 1:
        raise RuntimeError(f"Annotation has {len(ids)} genes but the matrix has {observed.shape[0]} columns")
    if not str(observed[1]).startswith(ids[0]):
        raise RuntimeError("Matrix gene columns are not in GEO annotation order")
    return [None, *symbols]


def model_columns(symbols: list[str | None], model_genes: list[str]) -> list[list[int]]:
    by_symbol: dict[str, list[int]] = {}
    for column, symbol in enumerate(symbols):
        if symbol:
            by_symbol.setdefault(symbol.upper(), []).append(column)
    columns = []
    matched = 0
    for gene in model_genes:
        hits = by_symbol.get(gene.upper(), [])
        columns.append(hits)
        matched += bool(hits)
    if matched == 0:
        raise RuntimeError("No sci-Plex gene symbols matched the model gene list")
    print(f"sci-Plex gene overlap {matched}/{len(model_genes)}", flush=True)
    return columns


class _Counts:
    """Row reader that keeps the sci-Plex matrix open across the cohort screen."""

    def __init__(self, h5ad: Path, columns: list[list[int]], n_source_genes: int):
        self.n_source_genes = n_source_genes
        self.n_model_genes = len(columns)
        self.destinations: list[list[int]] = [[] for _ in range(n_source_genes)]
        for model_index, cols in enumerate(columns):
            for column in cols:
                self.destinations[column].append(model_index)
        self.handle = h5py.File(h5ad, "r")
        self.indptr = self.handle["X/indptr"][:]
        self.indices = self.handle["X/indices"]
        self.values = self.handle["X/data"]

    def close(self) -> None:
        self.handle.close()

    def read(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows)
        out = np.zeros((rows.size, self.n_model_genes), dtype=np.float32)
        order = np.argsort(rows, kind="mergesort")
        for out_row, source_row in zip(order, rows[order], strict=True):
            start = int(self.indptr[int(source_row)])
            end = int(self.indptr[int(source_row) + 1])
            if start == end:
                continue
            for gene_id, count in zip(self.indices[start:end], self.values[start:end], strict=True):
                gene = int(gene_id)
                if count < 0:
                    raise RuntimeError("Negative count in sci-Plex matrix")
                if gene < 0 or gene >= self.n_source_genes:
                    continue
                for model_index in self.destinations[gene]:
                    out[int(out_row), model_index] += float(count)
        return out


def _control_label(obs: pd.DataFrame, dose_col: str, pert_col: str) -> tuple[object, str]:
    control_dose = obs[dose_col].min()
    label = obs.loc[obs[dose_col].eq(control_dose), pert_col].astype(str).value_counts().idxmax()
    return control_dose, str(label)


def _matches(series: pd.Series, value) -> pd.Series:
    if value is None:
        return pd.Series(True, index=series.index)
    if pd.api.types.is_numeric_dtype(series):
        return series.eq(float(value))
    return series.astype(str).eq(str(value))


def _eligible(obs: pd.DataFrame, cfg: dict, n_context: int, n_truth: int, n_query: int):
    columns = cfg["sciplex"]["columns"]
    line_col, time_col, dose_col, pert_col = columns["cell_line"], columns["time"], columns["dose"], columns["perturbation"]
    screen = cfg["sciplex"]
    work = obs.dropna(subset=[line_col, time_col, dose_col, pert_col]).copy()
    control_dose, control = _control_label(work, dose_col, pert_col)
    needed = n_context + n_truth
    treated = work[work[pert_col].astype(str).ne(control)]
    for column, key in ((line_col, "cell_line"), (time_col, "time"), (dose_col, "dose")):
        treated = treated[_matches(treated[column], screen.get(key))]
    counts = treated.groupby([line_col, time_col, dose_col, pert_col], observed=True).size()
    counts = counts[counts >= needed]
    if counts.empty:
        raise RuntimeError(f"No perturbation has {needed} cells (context {n_context} + held-out {n_truth})")

    control_rows: dict[tuple, np.ndarray] = {}
    records = []
    for (line, time, dose, name), n_cells in counts.items():
        key = (line, time)
        if key not in control_rows:
            pool = work.loc[
                work[line_col].astype(str).eq(str(line))
                & work[time_col].eq(time)
                & work[dose_col].eq(control_dose)
                & work[pert_col].astype(str).eq(control),
                "_row",
            ].to_numpy()
            control_rows[key] = pool
        if control_rows[key].size < n_query + n_context:
            continue
        pool = treated.loc[
            treated[line_col].astype(str).eq(str(line))
            & treated[time_col].eq(time)
            & treated[dose_col].eq(dose)
            & treated[pert_col].eq(name),
            "_row",
        ].to_numpy()
        records.append({"line": line, "time": time, "dose": dose, "name": name, "n_cells": int(n_cells), "rows": pool})
    if not records:
        raise RuntimeError("No perturbation group has a large enough control pool")
    return control, control_dose, control_rows, records


def _spread(chosen: list[dict], distance) -> float:
    gaps = [
        distance(left["delta"], right["delta"])
        for index, left in enumerate(chosen)
        for right in chosen[index + 1 :]
    ]
    return float(np.mean(gaps)) if gaps else 0.0


def _greedy_diverse(pool: list[dict], cap: int, distance) -> list[dict]:
    ranked = sorted(pool, key=lambda item: (-item["norm"], str(item["name"])))
    chosen = [ranked[0]]
    rest = ranked[1:]
    while len(chosen) < cap and rest:
        rest.sort(key=lambda item: (-min(distance(item["delta"], other["delta"]) for other in chosen), -item["norm"], str(item["name"])))
        chosen.append(rest.pop(0))
    return chosen


def _pick(groups: dict, cap: int, mode: str, null_norm: dict, distance, multiple: float = 1.0):
    best = None
    for key, items in groups.items():
        if mode == "strongest":
            if len(items) < cap:
                continue
            chosen = sorted(items, key=lambda item: (-item["norm"], -item["n_cells"], str(item["name"])))[:cap]
            rank = (sum(item["norm"] for item in chosen), sum(item["n_cells"] for item in chosen))
        elif mode == "diverse":
            floor = float(null_norm[(key[0], key[1])]) * float(multiple)
            pool = [item for item in items if item["norm"] > floor]
            if len(pool) < cap:
                continue
            chosen = _greedy_diverse(pool, cap, distance)
            rank = (_spread(chosen, distance), min(item["norm"] for item in chosen))
        else:
            raise ValueError(f"Unknown selection {mode!r}")
        if best is None or rank > best[0]:
            best = (rank, key, chosen, _spread(chosen, distance))
    if best is None:
        return None
    return best[1], best[2], best[3]


def load_cohort(cfg: dict, model_genes: list[str], n_context: int, n_query: int, n_truth: int, generator: np.random.Generator) -> dict:
    """Pick the dose whose strongest compounds move expression the most, then load those cells.

    Cell count alone prefers compounds that leave a lot of cells behind, which on sci-Plex
    are often the ones with little transcriptional effect. The screen ranks every
    window-sized compound by its held-out expression change and keeps the strongest.
    """
    from .de import expression_delta
    from .metrics import profile_shift
    from .metrics import profile_shift

    h5ad, annotation = ensure_inputs(cfg)
    backed = ad.read_h5ad(h5ad, backed="r")
    columns_cfg = cfg["sciplex"]["columns"]
    obs = backed.obs[list(columns_cfg.values())].copy()
    obs["_row"] = np.arange(backed.n_obs)
    n_vars = int(backed.n_vars)
    symbols = load_symbols(annotation, backed.var["ensembl_id"])
    backed.file.close()
    columns = model_columns(symbols, model_genes)
    control, control_dose, control_rows, records = _eligible(obs, cfg, n_context, n_truth, n_query)
    cap = int(cfg["sciplex"]["max_perturbations"])
    if cap < 2:
        raise RuntimeError("max_perturbations must be at least 2 so discrimination is defined")

    reader = _Counts(h5ad, columns, n_vars)
    try:
        queries = {}
        query_rows = {}
        context_rows = {}
        for key in sorted(control_rows, key=lambda item: (str(item[0]), float(item[1]) if pd.api.types.is_number(item[1]) else str(item[1]))):
            if control_rows[key].size < n_query + n_context:
                continue
            picked = generator.choice(control_rows[key], size=n_query + n_context, replace=False)
            query_rows[key] = picked[:n_query]
            context_rows[key] = picked[n_query:]
            queries[key] = reader.read(query_rows[key])

        scored = []
        ordered = sorted(records, key=lambda item: (str(item["line"]), str(item["time"]), float(item["dose"]), str(item["name"])))
        for index, record in enumerate(ordered, start=1):
            key = (record["line"], record["time"])
            if key not in queries or record["rows"].size < n_context + n_truth:
                continue
            truth_rows = generator.choice(record["rows"], size=n_truth, replace=False)
            truth = reader.read(truth_rows)
            record = dict(record)
            record["truth_rows"] = truth_rows
            delta = expression_delta(truth, queries[key])
            record["norm"] = float(np.linalg.norm(delta))
            record["delta"] = np.asarray(delta, dtype=np.float32)
            scored.append(record)
            if index == 1 or index % 25 == 0 or index == len(ordered):
                print(f"screened {index}/{len(ordered)}", flush=True)

        groups: dict[tuple, list] = {}
        for record in scored:
            groups.setdefault((record["line"], record["time"], record["dose"]), []).append(record)
        null_norm = {}
        for key, rows in context_rows.items():
            null_norm[key] = float(np.linalg.norm(expression_delta(reader.read(rows[:n_truth]), queries[key])))
            print(f"null delta {key[0]} t={key[1]} {null_norm[key]:.2f}", flush=True)

        selections = [str(name) for name in cfg["sciplex"].get("selections") or ["strongest"]]
        multiple = float(cfg["sciplex"].get("diverse_null_multiple", 1.0))
        drawn: dict[tuple, np.ndarray] = {}

        def context_for(record):
            key = (str(record["line"]), str(record["time"]), float(record["dose"]), str(record["name"]))
            if key not in drawn:
                remaining = np.setdiff1d(record["rows"], record["truth_rows"], assume_unique=False)
                drawn[key] = generator.choice(remaining, size=n_context, replace=False)
            return drawn[key]

        cohorts = []
        for mode in selections:
            picked = _pick(groups, cap, mode, null_norm, profile_shift, multiple)
            if picked is None:
                largest = max((len(items) for items in groups.values()), default=0)
                raise RuntimeError(f"Selection {mode!r} found no dose with {cap} usable perturbations (largest group has {largest})")
            (line, time, dose), chosen, spread = picked
            perturbations = {}
            for record in chosen:
                name = str(record["name"])
                perturbations[name] = {
                    "context": reader.read(context_for(record)),
                    "truth": reader.read(record["truth_rows"]),
                }
                print(f"loaded {mode} {name} delta_norm={record['norm']:.2f}", flush=True)
            info = {
                "cell_line": str(line),
                "time": float(time) if pd.api.types.is_number(time) else str(time),
                "dose": float(dose),
                "control": control,
                "control_dose": float(control_dose),
                "perturbations": list(perturbations),
                "perturbation_cells": {str(record["name"]): record["n_cells"] for record in chosen},
                "screen_delta_norm": {str(record["name"]): record["norm"] for record in chosen},
                "selection": mode,
                "diverse_null_multiple": multiple,
                "pairwise_shift": spread,
                "null_delta_norm": null_norm[(line, time)],
                "control_cells": int(control_rows[(line, time)].size),
                "n_screened": len(scored),
                "n_context": n_context,
                "n_query": n_query,
                "n_truth": n_truth,
            }
            print("sci-Plex cohort", json.dumps(info), flush=True)
            cohorts.append({
                "info": info,
                "query": queries[(line, time)],
                "control_context": reader.read(context_rows[(line, time)]),
                "perturbations": perturbations,
            })
        compounds = [
            {
                "name": str(record["name"]),
                "line": record["line"],
                "time": record["time"],
                "dose": float(record["dose"]),
                "n_cells": record["n_cells"],
                "norm": record["norm"],
                "rows": record["rows"],
                "truth_rows": record["truth_rows"],
            }
            for record in scored
        ]
    finally:
        reader.close()

    return {
        "cohorts": cohorts,
        "compounds": compounds,
        "queries": queries,
        "control_context_rows": context_rows,
        "control": control,
        "h5ad": h5ad,
        "columns": columns,
        "n_vars": n_vars,
    }
