# Results

Three branches, kept separate from `main`. The checkpoint is `arcinstitute/Stack-Large-Aligned` (`bc_large_aligned.ckpt`). `src/stack` is unchanged on all three.

## Perturbation benchmark

[PR #3](https://github.com/arihantjain4/stack-multimodal/pull/3), branch `cursor/stack-benchmark-afa0`. No training.

sci-Plex3, MCF7, 24 h, 10 µM. The cohort is the three HDAC inhibitors with the largest expression changes that fill the 512-cell window: Panobinostat, Pracinostat, and Abexinostat. Their real deltas correlate at about 0.97. Headline context ratio 0.4 is 333 context cells and 179 query cells. The prediction is one seeded negative-binomial draw. A second run the same afternoon reproduced the table.

| | STACK | other-compound baseline |
| --- | ---: | ---: |
| Pearson delta | 0.490 | 0.970 |
| Discrimination | 0.667 | 0.333 |
| Spearman log fold change, significant genes | 0.782 | |
| PR-AUC | 0.396 | |
| DE overlap | 0.493 | |
| DE-count Spearman | 0.500 | |

Growing the context from 154 cells to 333 gains +0.008 Pearson. Swapping, reordering, or removing the context moves the mean profile by about 0.007. The draw calls about 8,150 genes significant, against about 2,600–2,800 in the data.

Saved generations, scored only as a context shift: cortical organoid age shift 0.056, previous sci-Plex generation shift 0.008.

## Bulk RNA-seq

[PR #2](https://github.com/arihantjain4/stack-multimodal/pull/2), branch `cursor/stack-bulk-adaptation-36fa`.

Hidden-gene Pearson r on log-CPM. LOO is the leave-one-out mean of the other profiles in the window. GENtoniK is GSE172544 (29 samples, median ~2×10⁷ reads). MCF7/A549 is 96 ARCHS4 bulk samples.

| | GENtoniK | MCF7/A549 | organoid pb400 | sci-Plex pb400 | organoid cells | sci-Plex cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LOO mean | 0.954 | 0.823 | 0.859 | 0.836 | 0.395 | 0.223 |
| STACK as-is | 0.293 | 0.427 | 0.689 | 0.557 | 0.421 | 0.256 |
| depth_scale_x1 | 0.840 | 0.787 | 0.858 | 0.663 | 0.421 | 0.257 |
| thin_ensemble_x1 | 0.858 | 0.778 | 0.857 | 0.754 | 0.422 | 0.258 |
| pseudocell_x10 | 0.839 | 0.766 | 0.856 | 0.696 | 0.421 | 0.256 |
| context_x1 | 0.955 | 0.872 | 0.916 | 0.866 | 0.511 | 0.352 |
| context_x1_pool_prior | 0.869 | 0.833 | 0.843 | 0.672 | 0.475 | 0.316 |
| film_lora_adapter (667k) | 0.865 | 0.874 | 0.845 | 0.735 | 0.430 | 0.241 |
| bulk_head (592k) | 0.872 | 0.867 | 0.832 | 0.717 | 0.395 | 0.245 |
| side_channel (1.02M + head) | 0.898 | 0.893 | 0.826 | 0.730 | 0.396 | 0.249 |
| PCA control | 0.824 | 0.849 | 0.694 | 0.676 | 0.288 | 0.158 |

The backbone stayed frozen. Trained methods used 384 ARCHS4 samples from GEO series disjoint from the eval sets. `bulk_head` ran 12 epochs (validation r 0.791 → 0.793). `side_channel` ran 600 steps (validation r 0.777 → 0.797). `film_lora` ran 400 steps.

Rescaling bulk counts to the median single-cell library (~2.2k reads) does most of the recovery and leaves single cells alone. `context_x1` is the only method that reaches the LOO mean on GENtoniK (0.955 vs 0.954). Assigning MCF7/A549 bulk to sci-Plex pseudobulk centroids goes from 68% to 97% correct after that rescaling.

On GENtoniK cocktail-vs-DMSO fold changes, imputed hidden genes: PCA control r = 0.43, best STACK variant 0.26, unmodified STACK 0.07.

## CPU adapter

[PR #4](https://github.com/arihantjain4/stack-multimodal/pull/4), branch `cursor/stack-cpu-training-84bb`.

Same sci-Plex window as the benchmark, plus a second cohort. `strongest` is the three HDACs above (pairwise shift 0.039, split-half Pearson 0.983). `diverse` is Panobinostat, Tacedinaline, and NVP-BSK805 (pairwise shift 0.46, baseline 0.560, split-half 0.924). Headline ratio 0.4 is again 333 context cells and 179 query cells.

The adapter is LoRA rank 8 on the last two cross-cell attentions (layers 7 and 8) plus a rank-16 residual from the mean context embedding to the query logits. 217,806,513 parameters stay frozen. 419,408 train. The 200-step run held out every compound in either cohort. Loss at step 1 was 1.484, the lowest step was 0.681, the last ten steps average about 0.83, and step 200 was 0.914.

Frozen checkpoint, then the same cells with the step-200 adapter. `context_prior` is the observed context cells and does not use the model, so it stays put.

| Cohort | Readout | Frozen | Adapter | Other-drug baseline | Removed shift |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 HDACs | sample | 0.491 | 0.608 | 0.970 | 0.008 → 0.024 |
| 3 HDACs | mean | 0.423 | 0.509 | 0.970 | ~0 |
| 3 HDACs | context_prior | 0.978 | 0.978 | 0.970 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.437 | 0.574 | 0.560 | 0.008 → 0.023 |
| Panobinostat / Tacedinaline / NVP-BSK805 | mean | 0.376 | 0.510 | 0.560 | ~0 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.883 | 0.560 | 0.083 |

On the frozen checkpoint, `context` and `context_prior` match to three decimals (0.978 and 0.883). The draw calls about 8,150 genes significant. After the adapter that falls to about 6,900, against about 2,600–2,800 real genes on the HDACs. Discrimination of the draw stays 0.667. The tilted `context` readout moves from 0.978 to 0.948 on the HDACs and from 0.883 to 0.819 on the diverse cohort. On that diverse cohort the adapter draw, 0.574, is just above the other-drug baseline of 0.560.

A second 200-step run overwrote the adapter. `stack_benchmark/results/20261215T200522-0500.json`.

| Cohort | Readout | Pearson delta | Other-drug baseline | Removed shift |
| --- | --- | ---: | ---: | ---: |
| 3 HDACs | sample | 0.607 | 0.970 | 0.025 |
| 3 HDACs | mean | 0.495 | 0.970 | ~0 |
| 3 HDACs | context_prior | 0.978 | 0.970 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.572 | 0.560 | 0.024 |
| Panobinostat / Tacedinaline / NVP-BSK805 | mean | 0.494 | 0.560 | ~0 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.560 | 0.083 |

On the HDACs the draw is 0.607 and calls 7,083 / 7,078 / 7,073 genes significant. On the diverse cohort the draw is 0.572. Discrimination stays 0.667. The tilted `context` readout is 0.952 on the HDACs and 0.819 on the diverse cohort.
