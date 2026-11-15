# STACK on bulk RNA-seq: what we tried

**Short version:** STACK falls apart on bulk, and it's almost entirely a depth problem, not a "bulk is a different modality" problem. Rescaling counts to single-cell depth before the log fixes most of it with zero training. On top of that, we can get to (or past) the "just average the other samples" baseline in two ways: decode relative to a sample's neighbours, or add a small trained head or side input on a frozen backbone. One caveat: on actual drug-response fold changes, a plain PCA imputer still beats every STACK variant.

## Why it breaks

STACK takes `log1p(raw counts)` with no library normalization, and `gene_reduction[0]` has learned a strong "sum over genes" direction (‖W·1‖ is ~15× what you'd get from a random sign vector). At ~2e7 reads that depth shift is ~80× the size of the actual expression content. Every bulk sample ends up at basically the same point in first-layer pre-activation space (pairwise cosine 0.997, vs 0.91 between cells) before attention even runs.

The tell: 400-cell pseudobulks break the same way, but the same pseudobulks binomially thinned back to ~2k reads behave just like single cells. So averaging cells is fine. It's the count scale that kills it.

## Setup

- **Bulk:** GENtoniK (GSE172544): 29 samples, 4 hESC/iPSC neuron lines, maturation cocktail vs DMSO, ~2e7 reads. Also 96 MCF7/A549 bulk samples from ARCHS4, spread across many GEO series.
- **Single-cell side:** SCP1756 organoid cells and sci-Plex3 vehicle nuclei, plus pseudobulks of k = 5–400 cells, plus versions thinned to single-cell depth.
- **Task:** hide 20% of genes across the whole window (64 profiles) and predict them. The score is Pearson r on log-CPM of the hidden, expressed genes. The bar is the leave-one-out mean of the other profiles in the window ("LOO" below).
- **Training data:** everything trained uses only 384 ARCHS4 bulk samples, one per series, with series disjoint from the eval sets. The backbone stays frozen and nothing in `src/stack` changed.

## The methods

No training:
- `depth_scale_x1`: `log1p(x · min(1, D/lib))`, where D is the median single-cell library (~2.2k). One line. `_x10` and `_x100` use 10× and 100× D.
- `thin_ensemble_x1`: 8 binomial thinnings to D, then average px and embeddings.
- `pseudocell_x10`: put the 8 thinnings of each sample in one window, as if they were cells of one population.
- `context_x1`: decode relative to neighbours, `p ∝ C · (px / C̃)^β`. C is the LOO mean of the neighbours' observed fractions, and C̃ is the LOO mean of the neighbours' px. β = 1 was fit on the training pool. It uses STACK only for "how does this sample differ from its peers", which it turns out to be good at.
- `context_x1_pool_prior`: the same thing, but C and C̃ come from training-pool averages, so it works on a single sample.

Trained, frozen backbone:
- `bulk_head` (0.59M params): a residual head on the frozen logits and embedding. It has a per-gene offset, a rank-32 low-rank term, a temperature, learned context terms, and per-gene NB dispersion fit for bulk.
- `side_channel` (1.0M + head): feeds the *full-depth* standardized log-CPM through a rank-32 bottleneck into the tokens, with a learned depth gate that's ~0 for cells and ~1 for bulk. It also has depth FiLM on the first layer. The idea is to give back the ~97% of quantitative information that rescaling throws away.
- `film_lora_adapter` (0.67M): our first attempt, with an input gene affine, depth FiLM and LoRA on `output_mlp`. It got superseded by the two above.
- `pca_imputer`: not STACK. It's a 64-PC ridge imputer fit on the same pool, so we can tell whether STACK adds anything.

## Results

Hidden-gene r:

| | GENtoniK bulk | MCF7/A549 bulk | organoid pb400 | sci-Plex pb400 | organoid cells | sci-Plex cells |
|---|---|---|---|---|---|---|
| LOO mean (bar) | 0.954 | 0.823 | 0.859 | 0.836 | 0.395 | 0.223 |
| STACK as-is | 0.293 | 0.427 | 0.689 | 0.557 | 0.421 | 0.256 |
| depth_scale_x1 | 0.840 | 0.787 | 0.858 | 0.663 | 0.421 | 0.257 |
| thin_ensemble_x1 | 0.858 | 0.778 | 0.857 | 0.754 | 0.422 | 0.258 |
| pseudocell_x10 | 0.839 | 0.766 | 0.856 | 0.696 | 0.421 | 0.256 |
| context_x1 | **0.955** | 0.872 | **0.916** | **0.866** | **0.511** | **0.352** |
| context_x1_pool_prior | 0.869 | 0.833 | 0.843 | 0.672 | 0.475 | 0.316 |
| film_lora_adapter | 0.865 | 0.874 | 0.845 | 0.735 | 0.430 | 0.241 |
| bulk_head | 0.872 | 0.867 | 0.832 | 0.717 | 0.395 | 0.245 |
| side_channel | 0.898 | **0.893** | 0.826 | 0.730 | 0.396 | 0.249 |
| pca_imputer | 0.824 | 0.849 | 0.694 | 0.676 | 0.288 | 0.158 |

Bootstrap CIs on the gain over LOO are about ±0.005, so anything bigger than ~0.01 is real for these samples. GENtoniK is only 29 samples, though.

What we take from it:
- **Depth rescaling is the big win:** +0.55 on GENtoniK and +0.36 on the cell lines, for free. Single cells are untouched. 10× D is about as good; 100× is already too deep for the frozen model.
- **Thinning ensembles help a bit,** mostly on sci-Plex pb400 and on embedding kNN. Pseudocell windows add nothing.
- **Decoding relative to neighbours is the strongest single thing we tried.** It's the only method that reaches LOO on GENtoniK, and it helps single cells too (+0.09). Keep in mind it uses the neighbours' values for the hidden genes, the same information the LOO bar uses.
- **The trained adapters beat LOO on the mixed MCF7/A549 cohort without any neighbour trick** (side channel +0.070), and they beat the PCA control everywhere. So STACK's latent space is pulling its weight. They don't beat context decoding on homogeneous cohorts. Our pool is one sample per series, so the adapters never learned to use batch-matched peers.
- **The trained head isn't gated, so single cells drop 0.01–0.03.** That's an easy next fix.

Some other things we checked:
- **Cross-modal:** nearest-centroid assignment of MCF7/A549 bulk against depth-matched sci-Plex pseudobulk centroids goes from 0.68 (as-is) to 0.97 with depth rescaling, on par with plain correlation.
- **Batch:** no variant clusters the cell-line bulk by GEO series instead of by line.
- **Drug response:** we hid genes in all 29 GENtoniK samples, imputed them, and compared the imputed cocktail-vs-DMSO log2FC to the measured one (which itself agrees with the published DESeq2 tables at r 0.79–0.91). Mean r across lines:
  - STACK as-is: 0.07
  - depth_scale_x1: 0.24
  - thin_ensemble_x1: 0.26
  - bulk_head: 0.22
  - side_channel: 0.18
  - context_x1: 0.14 (anchoring to neighbours flattens real differences)
  - **pca_imputer: 0.43**

  So for fine within-cohort contrasts, frozen STACK is still seeing bulk through a keyhole: after rescaling, only ~1–3% of expressed genes have an expected count ≥ 1.

## How to run it

```bash
cd bulk_stack
../.venv/bin/pip install -r requirements.txt   # once, on top of the stack package
../.venv/bin/python run_bulk.py --list         # all method names
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method depth_scale_x1
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method context_x1 --group-column cell_line
../.venv/bin/python run_bulk.py my_bulk.h5ad out.h5ad --method side_channel --symbol-column symbol
```

- **Input:** raw counts (it warns if they aren't integers). Genes are matched to the 15,012-gene panel by symbol, from `var_names` or `--symbol-column`. Panel genes you don't have are masked, so you get predictions for them.
- **Grouping:** `--group-column` keeps groups out of each other's windows. That matters for `context_x1`, since its "neighbours" are the other samples in the window.
- **Output:** `obsm["X_stack"]` (1,600-d embedding), `layers["predicted_fraction"]`, `layers["predicted_counts"]`, `var["measured"]`, and the settings in `uns["stack_bulk"]`.
- **Model and weights:** the checkpoint pulls from HF (`arcinstitute/Stack-Large-Aligned`) on first use. The trained weights are already in `results/`.

We checked all 13 methods through this script on GENtoniK, and they reproduce the benchmark numbers. The one exception is `side_channel`, which is off by 0.006 because missing genes now get masked instead of being fed as zeros. The full benchmark, training and figures are in `BULK_STACK.md` §11. The long version of everything (diagnosis, all 49 brainstormed ideas, more tables) is `BULK_STACK.md`.

## If we were changing STACK itself

- Depth-invariant inputs (log-CPM or rank), with log-depth fed in separately.
- Pre-norm layers.
- A real mask token.
- Per-sample masking in pretraining, so cross-sample attention learns to borrow values from peers.
- Training targets across 1e3–1e8 reads.
- Real bulk mixed into pretraining.

That's what it'd take to make it natively dual-modality rather than patched.
