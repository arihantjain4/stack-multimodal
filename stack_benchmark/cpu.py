"""CPU training setup for a small context-sensitive adapter on a frozen STACK checkpoint.

Nothing in this module steps the optimizer unless `train` is called with a step count.
`dry_run` loads the checkpoint, installs the adapter, and reports which weights would move.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import forward_window, load_model, window_split


class LoRALinear(nn.Module):
    """Frozen linear plus a zero-initialized low-rank update, so the network starts unchanged."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = float(alpha) / float(rank)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


class ContextResidual(nn.Module):
    """Add a low-rank function of the mean context embedding to the query logits.

    The last layer is zero, so the residual starts at zero and the pretrained
    composition is unchanged until this head learns something.
    """

    def __init__(self, embedding_dim: int, n_genes: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(embedding_dim, rank)
        self.up = nn.Linear(rank, n_genes, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, context_embedding: torch.Tensor, query_logits: torch.Tensor) -> torch.Tensor:
        delta = self.up(F.gelu(self.down(context_embedding)))
        return query_logits + delta


def _training(cfg: dict) -> dict:
    training = cfg.get("training")
    if not training:
        raise KeyError("config is missing the training section")
    return training


def install(model: nn.Module, training: dict) -> None:
    """Freeze the checkpoint and add LoRA on the last cross-cell attentions plus a context residual."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    last = int(training["lora_last_layers"])
    rank = int(training["lora_rank"])
    alpha = float(training["lora_alpha"])
    layers = list(model.layers)
    if last < 1 or last > len(layers):
        raise ValueError(f"lora_last_layers must be between 1 and {len(layers)}")
    for layer in layers[-last:]:
        layer.gene_attn.qkv = LoRALinear(layer.gene_attn.qkv, rank, alpha)
        layer.gene_attn.proj = LoRALinear(layer.gene_attn.proj, rank, alpha)
    embedding_dim = int(model.n_hidden) * int(model.token_dim)
    model.context_residual = ContextResidual(embedding_dim, int(model.n_genes), int(training["context_rank"]))
    model.context_residual.to(next(model.parameters()).device)


def parameter_report(model: nn.Module) -> dict:
    frozen = 0
    trainable = 0
    groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        if parameter.requires_grad:
            trainable += count
            kind = "context_residual" if name.startswith("context_residual") else "lora"
            groups[kind] = groups.get(kind, 0) + count
        else:
            frozen += count
    return {"frozen": frozen, "trainable": trainable, "trainable_groups": groups}


def attach_adapter(model: nn.Module, path) -> nn.Module:
    """Load an adapter file written by `train`. A null path leaves the checkpoint as published."""
    if not path:
        return model
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    install(model, payload["training"])
    named = dict(model.named_parameters())
    missing = [name for name in payload["trainable"] if name not in named]
    if missing:
        raise KeyError(f"Adapter has parameters the model did not install: {missing[:5]}")
    with torch.no_grad():
        for name, tensor in payload["trainable"].items():
            named[name].copy_(tensor.to(named[name].device))
    model.eval()
    return model


def _save(model: nn.Module, training: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable = {name: parameter.detach().cpu() for name, parameter in model.named_parameters() if parameter.requires_grad}
    torch.save({"training": training, "trainable": trainable}, path)
    print(f"saved adapter {path}", flush=True)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    denom = left.norm() * right.norm()
    if float(denom) == 0.0:
        return left.new_zeros(())
    return (left * right).sum() / denom


def _nll(truth: torch.Tensor, mean: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    n = min(truth.shape[0], mean.shape[0])
    y = truth[:n]
    mu = mean[:n].clamp_min(1e-8)
    th = theta[:n].clamp_min(1e-8)
    log_theta_mu = torch.log(th + mu)
    return -(
        th * (torch.log(th) - log_theta_mu)
        + y * (torch.log(mu) - log_theta_mu)
        + torch.lgamma(y + th)
        - torch.lgamma(th)
        - torch.lgamma(y + 1.0)
    ).mean()


def step_loss(window: dict, swapped: dict, truth: np.ndarray, control: np.ndarray, training: dict) -> torch.Tensor:
    """NB likelihood of held-out treated cells, plus a delta match that a swapped context must not get for free.

    The window mean is scaled to the query cells' library. The held-out cells have their own
    library, so the likelihood is evaluated after rescaling the mean to that library. The
    loss then scores composition, which is what the Pearson delta also scores.
    """
    device = window["mean_tensor"].device
    truth_t = torch.from_numpy(np.ascontiguousarray(truth, dtype=np.float32)).to(device)
    control_t = torch.from_numpy(np.ascontiguousarray(control, dtype=np.float32)).to(device)
    pred = torch.log1p(window["mean_tensor"]).mean(dim=0) - torch.log1p(control_t).mean(dim=0)
    real = torch.log1p(truth_t).mean(dim=0) - torch.log1p(control_t).mean(dim=0)
    swap = torch.log1p(swapped["mean_tensor"]).mean(dim=0) - torch.log1p(control_t).mean(dim=0)
    matched = _cosine(pred, real)
    swapped_match = _cosine(swap, real)
    truth_library = truth_t.sum(dim=1, keepdim=True).clamp_min(1.0)
    pred_library = window["mean_tensor"].sum(dim=1, keepdim=True).clamp_min(1.0)
    nll = _nll(truth_t, window["mean_tensor"] * (truth_library / pred_library), window["theta_tensor"])
    delta = 1.0 - matched
    margin = swapped_match - matched + float(training["swap_margin"])
    swap_loss = torch.relu(margin)
    return (
        float(training["loss_nb"]) * nll
        + float(training["loss_delta"]) * delta
        + float(training["loss_swap"]) * swap_loss
    )


def dry_run(cfg: dict) -> dict:
    """Install the adapter on the real checkpoint and report freeze counts. Does not take a step."""
    training = _training(cfg)
    model = load_model(cfg)
    install(model, training)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    torch.optim.AdamW(trainable, lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    report = parameter_report(model)
    report["lora_last_layers"] = int(training["lora_last_layers"])
    report["lora_rank"] = int(training["lora_rank"])
    report["context_rank"] = int(training["context_rank"])
    report["n_layers"] = int(model.n_layers)
    report["n_cells"] = int(model.n_cells)
    report["n_genes"] = int(model.n_genes)
    print(
        f"frozen {report['frozen']:,}  trainable {report['trainable']:,}  "
        f"lora {report['trainable_groups'].get('lora', 0):,}  "
        f"context_residual {report['trainable_groups'].get('context_residual', 0):,}",
        flush=True,
    )
    return report


def _eligible(compounds: list[dict], cohorts: list[dict]) -> list[dict]:
    held = {name for cohort in cohorts for name in cohort["info"]["perturbations"]}
    floors = {}
    for cohort in cohorts:
        floors[(str(cohort["info"]["cell_line"]), str(cohort["info"]["time"]))] = float(cohort["info"]["null_delta_norm"])
    kept = []
    for compound in compounds:
        floor = floors.get((str(compound["line"]), str(compound["time"])))
        if compound["name"] in held or floor is None or compound["norm"] <= floor:
            continue
        kept.append(compound)
    if len(kept) < 2:
        raise RuntimeError("Need at least two non-held-out compounds above the control noise floor to train")
    return kept


def train(cfg: dict, steps: int) -> Path:
    """Train the adapter for `steps` optimizer updates on real sci-Plex compounds held out of the benchmark cohorts."""
    from .sciplex import _Counts, load_cohort

    training = _training(cfg)
    if steps < 1:
        raise ValueError("steps must be at least 1")
    stack_cfg = cfg["stack"]
    model = load_model(cfg)
    install(model, training)
    model.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(training["lr"]), weight_decay=float(training["weight_decay"]))
    prompt = float(stack_cfg["prompt_ratio"])
    splits = [window_split(int(model.n_cells), prompt, float(ratio)) for ratio in stack_cfg["context_ratios"]]
    n_context = max(item[0] for item in splits)
    n_query = max(item[1] for item in splits)
    headline_context, headline_query = splits[-1]
    from .model import genelist_path, load_genes

    genes = load_genes(genelist_path(cfg))
    loaded = load_cohort(cfg, genes, n_context, n_query, headline_query, np.random.default_rng(int(training["seed"])))
    # The benchmark query block is the larger of the context sweep. Training uses the headline slice.
    pool = _eligible(loaded["compounds"], loaded["cohorts"])
    reader = _Counts(loaded["h5ad"], loaded["columns"], loaded["n_vars"])
    generator = np.random.default_rng(int(training["seed"]))
    call = dict(stack_cfg)
    call["context_ratio"] = float(stack_cfg["context_ratios"][-1])
    destination = Path(__file__).resolve().parent / cfg["paths"]["models"] / training["adapter_name"]
    try:
        for step in range(1, steps + 1):
            compound = None
            partner = None
            for _attempt in range(len(pool)):
                candidate = pool[int(generator.integers(0, len(pool)))]
                partners = [
                    other for other in pool
                    if other is not candidate and other["line"] == candidate["line"] and other["time"] == candidate["time"] and other["dose"] == candidate["dose"]
                ]
                if partners:
                    compound = candidate
                    partner = partners[int(generator.integers(0, len(partners)))]
                    break
            if compound is None or partner is None:
                raise RuntimeError("No compound shares a cell line, time and dose with another training compound")
            query = loaded["queries"][(compound["line"], compound["time"])][:headline_query]
            context = reader.read(generator.choice(np.setdiff1d(compound["rows"], compound["truth_rows"]), size=headline_context, replace=False))
            truth = reader.read(compound["truth_rows"][:headline_query])
            swapped_context = reader.read(generator.choice(np.setdiff1d(partner["rows"], partner["truth_rows"]), size=headline_context, replace=False))
            optimizer.zero_grad(set_to_none=True)
            matched = forward_window(model, context, query, call, int(generator.integers(0, 2**31 - 1)), enable_grad=True)
            swapped = forward_window(model, swapped_context, query, call, int(generator.integers(0, 2**31 - 1)), enable_grad=True)
            loss = step_loss(matched, swapped, truth, query, training)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, float(training["grad_clip"]))
            optimizer.step()
            print(f"step {step} loss {float(loss.detach()):.4f} {compound['name']}", flush=True)
            if step % int(training["save_every"]) == 0:
                _save(model, training, destination)
    finally:
        reader.close()
    _save(model, training, destination)
    return destination
