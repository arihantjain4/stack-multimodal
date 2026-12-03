Numbers from the benchmark, bulk RNA-seq, and CPU-adapter branches are in [RESULTS.md](RESULTS.md).

# BulkStack

BulkStack uses the published [Stack](https://www.biorxiv.org/content/10.64898/2026.01.09.698608v1) checkpoint (`arcinstitute/Stack-Large-Aligned`) on profiles that checkpoint was not trained to read. The backbone stays frozen. The work is the input handling, the small adapters, and the tests that say whether a prediction actually followed the biology in the window.

Stack was trained on single cells. A bulk library is about four orders of magnitude deeper, and a differentiation time course or a drug treatment is a shift between two profiles of the same cells. BulkStack is aimed at those two gaps.

## Bulk RNA-seq

Stack takes `log1p` of raw counts and has no library-size normalization. The first layer carries a strong sum-over-genes direction, so a sample at ~2×10⁷ reads lands far from any cell the model saw, and samples from different tissues pile up together. Pseudobulks of hundreds of real cells fail the same way. The same profiles thinned back to a single-cell library do not.

The target is a bulk count matrix over the Stack gene panel: hidden-gene imputation, an embedding that still separates samples, and a bulk profile that lands next to the matching single cells. The tests use GENtoniK, MCF7/A549 bulk from ARCHS4, and pseudobulks of the organoid and sci-Plex cells. Training, where it happens, uses other ARCHS4 series and does not touch the eval samples.

The wrappers are in [`bulk_stack`](bulk_stack/README.md). `src/stack` is unchanged. Hidden-gene recovery on real bulk starts at **0.293** on GENtoniK and **0.427** on MCF7/A549, against leave-one-out means of **0.954** and **0.823**. Rescaling counts to the median single-cell library (~2.2k) lifts GENtoniK to **0.840** and leaves single cells alone. Decoding relative to the other samples in the window (`context_x1`) reaches **0.955** on GENtoniK and **0.872** on the cell lines. On GENtoniK drug-response fold changes a 64-PC ridge control still leads (r **0.43** vs **0.26** for the best STACK variant).

## Neural stem-cell differentiation

Two public sets stand in for a differentiation trajectory.

**GENtoniK** ([GSE172544](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE172544)) is bulk RNA-seq of hPSC- and iPSC-derived neurons, four lines, a differentiation cocktail against DMSO. The question is the treatment effect: after the depth problem is handled, do cocktail-versus-DMSO fold changes on held-out genes match the measured ones.

**Cortical organoids** ([SCP1756](https://singlecell.broadinstitute.org/single_cell/study/SCP1756)) are the Levin atlas, scored from 23 days to 5 months. Generation is asked to rewrite one cell class in the context of another age. The intermediate-progenitor profiles and the age-to-age shift are in `engram_inference/`. That run is on `main`.

## Chemical perturbation

**sci-Plex3** (A549, MCF7, K562) is the screen. A query of untreated cells is paired with context cells of one compound, and the score is the held-out treated cells. The metrics are the State / Rhaister perturbation set. A second check asks whether swapping, reordering, or removing those context cells moves the prediction. A 419k-parameter adapter, trained on CPU on compounds held out of the scored cohorts, is the attempt to make the draw follow the context.

The scorer is [`stack_benchmark`](stack_benchmark/README.md), on `main`.

```bash
python -m stack_benchmark run
python -m stack_benchmark compare
```

## Where the experiments are

[RESULTS.md](RESULTS.md) has the numbers. The benchmark is on `main`, in [`stack_benchmark`](stack_benchmark/README.md). The bulk adapters are in [`bulk_stack`](bulk_stack/README.md) on this branch. The CPU adapter is still on its own branch.

| Branch | Pull request | What it adds |
| --- | --- | --- |
| `cursor/stack-bulk-adaptation-36fa` | [#2](https://github.com/arihantjain4/stack-multimodal/pull/2) | Depth rescaling, context decoding, and frozen-backbone adapters for bulk counts |
| `cursor/stack-cpu-training-84bb` | [#4](https://github.com/arihantjain4/stack-multimodal/pull/4) | Four readouts of the same window, and the CPU adapter |

`main` carries the Stack source under `src/stack`, the organoid and sci-Plex generation under `engram_inference/`, and the benchmark under `stack_benchmark/`.

## Stack

Install the package in this checkout with `pip install -e .`. The checkpoint is downloaded from Hugging Face when a run needs it. Training and generation entry points (`stack-train`, `stack-finetune`, `stack-embedding`, `stack-generation`) are the published ones.

If you use the Stack model, cite the Stack [paper](https://www.biorxiv.org/content/10.64898/2026.01.09.698608v1).

## Licenses

Stack code is [licensed](LICENSE) under CC BY-NC-SA 4.0.

The model weights and their outputs are under the [Arc Research Institute Stack Model Non-Commercial License](MODEL_LICENSE.md) and the [Acceptable Use Policy](MODEL_ACCEPTABLE_USE_POLICY.md).
