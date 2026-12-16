# STACK on bulk RNA-seq

TL;DR: Out of the box, STACK does badly on bulk, and the reason turned out to be pretty simple. It takes `log1p` of raw counts with no library normalization, and the first linear layer has a strong sum-over-genes direction (‖W·1‖ is about 15× a random vector). At bulk depth (~2e7 reads) that shift is roughly 80× the size of the actual expression signal, so every bulk sample lands in nearly the same spot before attention even runs. Pseudobulks of 400 cells break the same way, but thinned back to ~2k reads they behave like single cells again. So it's the count scale, not the averaging.

We tested on two bulk sets. One is GENtoniK (GSE172544): 29 neuron samples, cocktail vs DMSO, across 4 lines. The other is 96 MCF7/A549 bulk samples from ARCHS4. Alongside those we ran SCP1756 organoid cells, sci-Plex nuclei, and pseudobulks of both. The task: hide 20% of genes across a 64-profile window, predict them, and score Pearson r on log-CPM of the hidden expressed genes, against the leave-one-out (LOO) mean of the other profiles in the window. Anything trained used only 384 ARCHS4 bulk samples from series that don't overlap the eval sets. The backbone stayed frozen throughout.

## What we tried

The simplest fix, `depth_scale`, rescales counts to the median single-cell library (~2.2k) before the log. `thin_ensemble` does the same with 8 binomial thinnings and averages the outputs. `pseudocell` puts those 8 thinnings in one window as if they were cells. `context` decoding only uses STACK for how a sample differs from its neighbours: we take the neighbours' observed profile and multiply it by px / (neighbours' px). The `pool_prior` version uses averages from the training pool instead of neighbours, so it works on a single sample.

On the trained side, `bulk_head` is a 0.59M-param residual head on the frozen logits and embedding, with a bulk NB dispersion. `side_channel` (another 1.0M) feeds the full-depth profile through a low-rank path into the tokens, with a learned gate that stays shut for single cells. `film_lora` was our first attempt: an input affine, depth FiLM, and LoRA on `output_mlp`. As a control we fit a 64-PC ridge imputer on the same pool, which doesn't use STACK at all.

## Why not a new pretrain

We did not train a backbone from scratch, and we did not touch `src/stack`. The collapse was the count scale. Rescaling each profile to the median single-cell library before `log1p` gets most of the hidden-gene loss back with the published checkpoint frozen (`arcinstitute/Stack-Large-Aligned`). That library, D, is 2,205.5 reads: the median over every single cell in the benchmark, not the organoid-cell median of 2,356. The rescale is `min(1, D / library)`, so anything already that shallow is left alone.

The adapters are small and sit outside the checkpoint: `bulk_head` is 0.59M parameters (12 epochs, validation r 0.791 → 0.793), `side_channel` is another 1.0M (600 steps, validation r 0.777 → 0.797), `film_lora` is 667k (400 steps). They were fit on 384 ARCHS4 samples from series that do not overlap the eval sets. A from-scratch pretrain is the dual-modality model in `BULK_STACK.md` section 9. Ideas that need it are marked Arch in the brainstorm table, and none of them were run.

## What attention does on bulk

STACK's cell sampler was not replaced. This benchmark does not use it.

`make_windows` shuffles profiles into windows of 64 and wraps the last window so it is full. `run_window` calls `_run_attention_layers` with no attention mask. There is no prompt, no context, and no query. Every profile in the window attends to the others. That is the masked-reconstruction forward, not `get_incontext_prediction`.

`depth_scale` is still one row per sample. It does not draw a population of fake cells. `thin_ensemble` draws 8 binomial thinnings, runs each as its own window, and averages the outputs. Only `pseudocell` stacks those thinnings into one window and treats them as cells. The context-versus-query draw lives in the sci-Plex benchmark. It still samples real cells, and it was not pointed at these formatted bulk profiles.

## Results

Hidden-gene r:

| | GENtoniK | MCF7/A549 | organoid pb400 | sci-Plex pb400 | organoid cells | sci-Plex cells |
|---|---|---|---|---|---|---|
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

Rescaling alone gets most of the way there (0.29 to 0.84 on GENtoniK, 0.43 to 0.79 on the cell lines) and leaves single cells alone. That 0.84 is `depth_scale_x1` on formatted counts, not the published checkpoint on native bulk. Native GENtoniK is 0.29 against an LOO of 0.95, so the jump is not out-of-the-box bulk performance, and 0.84 is still under the LOO. Context decoding is the best thing we found, and it's the only method that reaches the LOO mean on GENtoniK. It helps single cells too, though it leans on the neighbours' values for the hidden genes, same as the LOO baseline does. The trained adapters beat LOO on the mixed MCF7/A549 cohort without using neighbours, and they beat the PCA control on every set. The head isn't gated yet, though, so single cells drop by 0.01–0.03.

Rescaling also fixes cross-modal matching. Assigning the cell-line bulk to sci-Plex pseudobulk centroids goes from 68% to 97% correct. The one place STACK still loses is drug response. We imputed hidden genes in GENtoniK and compared cocktail-vs-DMSO fold changes to the measured ones. There the PCA control gets r = 0.43, the best STACK variant 0.26, and unmodified STACK 0.07.

## Running it

```bash
cd bulk_stack
../.venv/bin/pip install -r requirements.txt
../.venv/bin/python run_bulk.py --list
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method depth_scale_x1
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method context_x1 --group-column cell_line
```

The input is an h5ad of raw counts. Genes get matched to the STACK panel by symbol, from `var_names` or a column you pass with `--symbol-column`. Any panel genes you're missing get masked, so you get predictions for them. `--group-column` keeps groups out of each other's windows, which mostly matters for the context methods.

The output has the embedding in `obsm["X_stack"]` and the predicted profile in `layers["predicted_fraction"]` and `layers["predicted_counts"]`. The checkpoint downloads from HF on first run, and the trained weights are already in `results/`. We ran all 13 methods through this script on GENtoniK and got the benchmark numbers back (`side_channel` comes out 0.006 off, because missing genes now get masked instead of zeroed). The full details are in `BULK_STACK.md`.
