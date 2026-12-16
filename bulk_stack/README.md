# STACK on bulk RNA-seq

The published checkpoint takes a bulk count vector, and it does badly. The reason is the count scale. The input is `log1p` of raw counts with no library normalization, and the first linear layer has a strong sum-over-genes direction (‖W·1‖ is about 15× a random vector). At bulk depth (~2×10⁷ reads) that shift is about 80× the expression signal, so every bulk sample lands in nearly the same place before attention runs. Pseudobulks of 400 cells break the same way. The same profiles thinned to ~2k reads behave like single cells. Averaging is fine. The depth is what breaks the model.

`src/stack` is unchanged. Every wrapper and adapter is in this folder, around the frozen checkpoint. The long record, including the status of each brainstormed idea, is [`BULK_STACK.md`](BULK_STACK.md).

## Data and task

Two real bulk sets: GENtoniK (GSE172544, 29 neuron samples, cocktail vs DMSO, 4 lines) and 96 MCF7/A549 samples from ARCHS4. Alongside them, SCP1756 organoid cells, sci-Plex nuclei, and pseudobulks of both. The task hides 20% of genes in a 64-profile window and scores Pearson r on log-CPM of the hidden expressed genes, against the leave-one-out mean of the other profiles.

## Architecture

Training-free:

- `depth_scale` rescales counts to the median single-cell library before the log. That library is 2,205.5 reads, the median over every benchmark single cell (organoid cells alone sit at 2,356). The factor is `min(1, D / library)`, so profiles already that shallow pass through. Each sample stays one row. This is input formatting, not a new model: native GENtoniK is 0.293 against an LOO of 0.954, and 0.840 is the same set after `depth_scale_x1`.
- `thin_ensemble` draws 8 binomial thinnings to that depth, runs each window separately, and averages the outputs. `pseudocell` is the only variant that stacks those thinnings into one window as if they were cells.
- `context` keeps the neighbours' observed profile and multiplies it by the model's composition ratio, px over the neighbours' px. `context_x1_pool_prior` uses the training-pool mean instead of neighbours, so it runs on one sample.

Trained, backbone frozen, on 384 ARCHS4 samples from GEO series that do not overlap the eval sets (no MCF7/A549). Ten percent held out by series. Windows are an anchor plus its nearest pool neighbours. Each step hides a random 10–40% of genes and mixes native depth with random thinnings.

- `film_lora` (667k): per-gene input affine, depth FiLM on the first-layer pre-activation, LoRA rank 16 on the last `output_mlp` linear. 400 steps, multinomial NLL plus log-CPM MSE.
- `bulk_head` (592k): residual on the frozen logits and embedding, `logits' = (1+τ)·logits + δ + U·GELU(V·e) + α ⊙ log(C+ε) + γ ⊙ log(C̃+ε)`, plus a per-gene bulk negative-binomial dispersion. 12 epochs on cached embeddings. Validation r 0.791 → 0.793. Learned τ = −0.27.
- `side_channel` (1.02M plus the head): native-depth log-CPM through a rank-32 bottleneck into the tokens, added after `gene_reduction` with a depth gate. The gate is ~3×10⁻⁴ on single cells and ~1 on bulk. 600 steps, validation r 0.777 → 0.797.
- `pca_imputer`: 64-PC ridge on the same pool. No STACK. The control.

Output-changing parameters start at zero, so an untrained adapter matches the checkpoint.

This is formatting plus frozen adapters, not a from-scratch pretrain. `src/stack` is unchanged. The published checkpoint stays frozen because the failure was library depth, and the one-line rescale recovers most of the hidden-gene loss. The trained pieces are 592k (`bulk_head`), 1.02M plus that head (`side_channel`), and 667k (`film_lora`), fit on the 384-sample pool. A backbone trained from scratch on bulk and single cells is the recommendation in [`BULK_STACK.md`](BULK_STACK.md) section 9. It was not run. Brainstorm ideas that need it are marked Arch.

## What the window is

The cell sampler inside STACK was not changed, and this folder does not call it. `make_windows` shuffles profiles into windows of 64 and wraps the last window so every window is full. `run_window` passes that window to `_run_attention_layers` with no attention mask, so there is no prompt, context, or query split. Every profile attends across the window. That is masked reconstruction, not `get_incontext_prediction`. Context-versus-query sampling is the sci-Plex generation path, and it still draws real cells.

## Results

Hidden-gene r. LOO is the leave-one-out mean of the other profiles.

| | GENtoniK | MCF7/A549 | organoid pb400 | sci-Plex pb400 | organoid cells | sci-Plex cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LOO mean | 0.954 | 0.823 | 0.859 | 0.836 | 0.395 | 0.223 |
| STACK as-is | 0.293 | 0.427 | 0.689 | 0.557 | 0.421 | 0.256 |
| depth_scale_x1 | 0.840 | 0.787 | 0.858 | 0.663 | 0.421 | 0.257 |
| thin_ensemble_x1 | 0.858 | 0.778 | 0.857 | 0.754 | 0.422 | 0.258 |
| pseudocell_x10 | 0.839 | 0.766 | 0.856 | 0.696 | 0.421 | 0.256 |
| context_x1 | 0.955 | 0.872 | 0.916 | 0.866 | 0.511 | 0.352 |
| context_x1_pool_prior | 0.869 | 0.833 | 0.843 | 0.672 | 0.475 | 0.316 |
| film_lora_adapter | 0.865 | 0.874 | 0.845 | 0.735 | 0.430 | 0.241 |
| bulk_head | 0.872 | 0.867 | 0.832 | 0.717 | 0.395 | 0.245 |
| side_channel | 0.898 | 0.893 | 0.826 | 0.730 | 0.396 | 0.249 |
| PCA control | 0.824 | 0.849 | 0.694 | 0.676 | 0.288 | 0.158 |

Rescaling does most of the work and leaves single cells alone. Context decoding is the only method that reaches the LOO mean on GENtoniK. It also helps single cells. It uses the neighbours' values for the hidden genes, the same information the LOO bar uses. The trained adapters beat LOO on the mixed MCF7/A549 cohort without neighbours, and they beat the PCA control on every set. The head is not depth-gated, so single cells drop by about 0.01–0.03. The side channel's input path is gated off for cells.

Rescaling also fixes cross-modal matching. Assigning cell-line bulk to sci-Plex pseudobulk centroids goes from 68% to 97% correct.

Drug response is the place STACK still loses. Imputed hidden genes in GENtoniK, cocktail-vs-DMSO fold change against the measured one: PCA control r = 0.43, best STACK variant 0.26, unmodified STACK 0.07.

## Run

```bash
cd bulk_stack
../.venv/bin/pip install -r requirements.txt
../.venv/bin/python run_bulk.py --list
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method depth_scale_x1
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method context_x1 --group-column cell_line
```

The input is an h5ad of raw counts. Genes are matched to the STACK panel by symbol. The checkpoint downloads from Hugging Face on first use. Trained weights are already in `results/`. The output embedding is `obsm["X_stack"]`. Predicted profiles are `layers["predicted_fraction"]` and `layers["predicted_counts"]`.
