"""Run STACK, or one of the bulk adaptations, on your own count matrix.

Usage:
  python run_bulk.py --list
  python run_bulk.py INPUT.h5ad OUTPUT.h5ad --method depth_scale_x1
  python run_bulk.py INPUT.h5ad OUTPUT.h5ad --method context_x1 --group-column cell_line
  python run_bulk.py INPUT.h5ad OUTPUT.h5ad --method side_channel --symbol-column symbol

INPUT.h5ad holds raw counts (samples x genes). Genes are matched to the STACK
panel by symbol, from var_names or from --symbol-column. Panel genes with no
match in the input are hidden from the model, so it predicts them.

OUTPUT.h5ad keeps the input obs and has, on the 15,012-gene STACK panel:
  X                         the input counts mapped to the panel
  layers["predicted_fraction"]  the model's predicted expression profile (rows sum to 1)
  layers["predicted_counts"]    that profile times each sample's library size
  obsm["X_stack"]           the 1,600-dimensional STACK embedding
  var["measured"]           False for panel genes that were missing from the input
"""

from __future__ import annotations

import argparse
import json

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from common import load_config, load_gene_list, load_stack, path, set_threads, symbol_matrix

UNMODIFIED = "baseline"


def methods(cfg: dict) -> dict[str, str]:
    described = {UNMODIFIED: "unmodified STACK"}
    for name, spec in cfg["adapter"]["variants"].items():
        described[name] = ", ".join(f"{k}={v}" for k, v in spec.items())
    return described


def reference_depth(cfg: dict) -> float:
    """The configured depth; with "auto", the benchmark's single-cell median, or the value saved with the trained head."""
    setting = cfg["adapter"]["reference_depth"]
    if setting != "auto":
        return float(setting)
    if (path(cfg, "data") / "profiles.h5ad").exists():
        from train_adapter import reference_depth as from_profiles

        return from_profiles(cfg)
    saved = path(cfg, "results") / "bulk_head.pt"
    if saved.exists():
        return float(torch.load(saved, map_location="cpu")["reference_depth"])
    raise FileNotFoundError("reference_depth is 'auto' but neither data/profiles.h5ad nor results/bulk_head.pt exists")


def windows(groups: np.ndarray, size: int) -> list[np.ndarray]:
    """Consecutive windows of at most `size` samples, never mixing groups."""
    out = []
    for label in pd.unique(groups):
        members = np.flatnonzero(groups == label)
        out.extend(members[start : start + size] for start in range(0, members.size, size))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--method", help="a name from --list")
    parser.add_argument("--symbol-column", help="var column with gene symbols (default: var_names)")
    parser.add_argument("--group-column", help="obs column; samples are only windowed with others of the same value")
    parser.add_argument("--window-size", type=int, help="samples per window (default: benchmark.window_size)")
    parser.add_argument("--list", action="store_true", help="print the available methods and exit")
    args = parser.parse_args()

    cfg = load_config()
    available = methods(cfg)
    if args.list:
        for name, description in available.items():
            print(f"{name:24s} {description}")
        return
    if not (args.input and args.output and args.method):
        parser.error("INPUT, OUTPUT and --method are required (see --list)")
    if args.method not in available:
        parser.error(f"unknown method {args.method!r}; choose from {', '.join(available)}")

    set_threads()
    from run_variants import make_runner
    from stack_ops import run_window

    data = ad.read_h5ad(args.input)
    symbols = data.var[args.symbol_column].tolist() if args.symbol_column else list(data.var_names)
    model_genes = load_gene_list(cfg)
    mapper = symbol_matrix(symbols, model_genes)
    counts = sparse.csr_matrix(sparse.csr_matrix(data.X, dtype=np.float32) @ mapper)
    measured = np.asarray(mapper.sum(axis=0)).ravel() > 0
    if counts.nnz and not np.allclose(counts.data, np.rint(counts.data)):
        print("warning: input has non-integer values; STACK and every method here expect raw counts", flush=True)
    print(f"{data.n_obs} samples, {int(measured.sum())} / {len(model_genes)} panel genes measured", flush=True)

    model = load_stack(cfg)
    depth = reference_depth(cfg)
    runner = (lambda c, m: run_window(model, c, m)) if args.method == UNMODIFIED else make_runner(cfg, args.method, model, depth)
    groups = data.obs[args.group_column].astype(str).to_numpy() if args.group_column else np.zeros(data.n_obs, dtype=str)
    size = int(args.window_size or cfg["benchmark"]["window_size"])
    hidden = None if measured.all() else ~measured
    if args.method in cfg["adapter"]["variants"] and cfg["adapter"]["variants"][args.method].get("prior") == "window_loo":
        if pd.Series(groups).value_counts().min() < 2:
            print("warning: this method decodes relative to peers in the window; a window of one sample has no peers", flush=True)
        if hidden is not None:
            print("warning: genes missing from every sample have no peer values, so this method predicts them near zero", flush=True)

    fraction = np.zeros((data.n_obs, len(model_genes)), dtype=np.float32)
    embedding = None
    for window in windows(groups, size):
        out = runner(counts[window].toarray(), hidden)
        if embedding is None:
            embedding = np.zeros((data.n_obs, out.embeddings.shape[1]), dtype=np.float32)
        fraction[window] = out.px_scale
        embedding[window] = out.embeddings

    library = np.asarray(counts.sum(axis=1)).ravel()[:, None]
    result = ad.AnnData(
        X=counts,
        obs=data.obs.copy(),
        var=pd.DataFrame({"measured": measured}, index=pd.Index(model_genes, name="gene")),
        layers={"predicted_fraction": fraction, "predicted_counts": (fraction * library).astype(np.float32)},
        obsm={"X_stack": embedding},
    )
    result.uns["stack_bulk"] = json.dumps({
        "method": args.method,
        "spec": cfg["adapter"]["variants"].get(args.method, UNMODIFIED),
        "reference_depth": depth,
        "window_size": size,
        "group_column": args.group_column,
    })
    result.write_h5ad(args.output)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
