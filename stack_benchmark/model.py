"""Load the published STACK checkpoint and ask it for one in-context prediction."""

from __future__ import annotations

import os
import pickle
import sys
import zipfile
from pathlib import Path

import numpy as np

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, str(os.cpu_count() or 1))

_NP_CHAR_UPPER = np.char.upper


def _char_upper(values, *args, **kwargs):
    try:
        return _NP_CHAR_UPPER(values, *args, **kwargs)
    except TypeError:
        array = np.asarray(values)
        upper = np.array([str(item).upper() for item in array.ravel()])
        return upper.reshape(array.shape)


np.char.upper = _char_upper


def _root() -> Path:
    return Path(__file__).resolve().parent


def checkpoint_path(cfg: dict) -> Path:
    return _root() / cfg["paths"]["models"] / cfg["stack"]["checkpoint_name"]


def genelist_path(cfg: dict) -> Path:
    return _root() / cfg["paths"]["models"] / cfg["stack"]["genelist_name"]


def read_model_config(path: Path) -> dict:
    """Read Lightning hyperparameters without materializing the weights."""
    import torch

    original = torch._utils._rebuild_tensor_v2

    def _rebuild_stub(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
        return None

    torch._utils._rebuild_tensor_v2 = _rebuild_stub

    class _Unpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            return None

    try:
        with zipfile.ZipFile(path) as archive:
            with archive.open("archive/data.pkl") as handle:
                checkpoint_obj = _Unpickler(handle).load()
    finally:
        torch._utils._rebuild_tensor_v2 = original
    model_config = checkpoint_obj["hyper_parameters"]["model_config"]
    if "n_cells" not in model_config or "n_genes" not in model_config:
        raise KeyError("Checkpoint model_config is missing n_cells or n_genes")
    return model_config


def load_genes(path: Path) -> list[str]:
    with path.open("rb") as handle:
        genes = pickle.load(handle)
    return [str(gene) for gene in genes]


def window_split(n_cells: int, prompt_ratio: float, context_ratio: float) -> tuple[int, int]:
    ratio = prompt_ratio + context_ratio
    if not 0 < ratio < 1:
        raise ValueError(f"prompt_ratio + context_ratio must be between 0 and 1, got {ratio}")
    n_query = max(1, int(n_cells * (1.0 - ratio)))
    n_context = n_cells - n_query
    return n_context, n_query


def load_model(cfg: dict):
    import torch

    repo = _root().parent
    source = repo / "src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from stack.model_loading import load_model_from_checkpoint

    torch.set_num_threads(os.cpu_count() or 1)
    model = load_model_from_checkpoint(
        str(checkpoint_path(cfg)),
        model_class="ICL_FinetunedModel",
    )
    model.eval()
    return model


def _adata(counts: np.ndarray, genes: list[str], prefix: str):
    import anndata as ad
    import pandas as pd

    names = [f"{prefix}-{index}" for index in range(counts.shape[0])]
    return ad.AnnData(
        X=np.asarray(counts, dtype=np.float32),
        obs=pd.DataFrame(index=pd.Index(names, name="cell")),
        var=pd.DataFrame(index=pd.Index([str(gene) for gene in genes], name="gene")),
    )


def predict(model, context: np.ndarray, query: np.ndarray, genes: list[str], genelist: Path, stack_cfg: dict, seed: int) -> tuple[np.ndarray, int]:
    """One predict-mode window. Returns query-cell counts and how many entries were negative."""
    n_context, n_query = window_split(int(model.n_cells), float(stack_cfg["prompt_ratio"]), float(stack_cfg["context_ratio"]))
    if context.shape[0] != n_context or query.shape[0] != n_query:
        raise RuntimeError(
            f"Window at context_ratio {stack_cfg['context_ratio']} expects {n_context} context and {n_query} query cells, "
            f"got {context.shape[0]} and {query.shape[0]}"
        )
    result = model.get_incontext_prediction(
        _adata(context, genes, "context"),
        _adata(query, genes, "query"),
        str(genelist),
        prompt_ratio=float(stack_cfg["prompt_ratio"]),
        context_ratio=float(stack_cfg["context_ratio"]),
        mode="predict",
        batch_size=int(stack_cfg["batch_size"]),
        show_progress=False,
        num_workers=int(stack_cfg["num_workers"]),
        random_seed=int(seed),
        filter_organism=False,
    )
    dense = result.toarray() if hasattr(result, "toarray") else np.asarray(result)
    dense = np.asarray(dense, dtype=np.float64)
    negative = int((dense < 0).sum())
    if negative:
        dense = np.clip(dense, 0, None)
    if dense.shape[0] != query.shape[0]:
        raise RuntimeError(f"Prediction has {dense.shape[0]} cells, query has {query.shape[0]}")
    return dense, negative
