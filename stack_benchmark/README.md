# STACK benchmark

Scores a STACK checkpoint, lines saved runs up, and can train a small CPU adapter on the frozen weights. `src/stack` is unchanged. The baseline run on `main` scores one seeded draw and does not train. This branch adds three more readouts of the same window, a second cohort, and the 200-step adapter.

The perturbation numbers are the six metrics in Tahoe's [Rhaister](https://huggingface.co/tahoebio/Rhaister) `rhaister/state_metrics.py`, the State paper set (Adduri et al. 2025, Figure 2): `pearson_delta_mean`, `discrimination_mean`, `spearman_lfc_sig_mean`, `pr_auc_mean`, `de_overlap_mean`, `de_spearman_sig`. Deltas are mean log1p(counts), treated minus the same control cells. The context numbers ask whether the prediction depends on the cells in the window. `icl_gain` is headline Pearson minus Pearson at the first context ratio. `swapped`, `shuffled`, and `removed` are `1 - cosine` of the mean log1p profiles. `existing_generations` scores saved generation folders the same way, as a context shift only.

```bash
python -m stack_benchmark run
python -m stack_benchmark compare
python -m stack_benchmark train            # freeze split only, no step
python -m stack_benchmark train --steps 200
```

Run these from the repo root. `run` reads `stack_benchmark/config.yaml` and writes `stack_benchmark/results/<timestamp>.json`. `compare` prints one row per cohort and readout, oldest first.

## What a run does

sci-Plex is scored within one cell line. The query is untreated cells, the context is cells of one compound, and the truth is held-out cells of that compound. Compounds and doses come from the screen. A compound with many cells and no expression change is skipped. `max_perturbations`, `cell_line`, `time`, and `dose` in the config hold the cohort still.

`selections` keeps two cohorts. `strongest` is the dose whose largest expression changes are biggest: MCF7, 24 h, 10 µM, the HDAC inhibitors Panobinostat, Pracinostat, and Abexinostat. Their real deltas correlate about 0.97, pairwise shift 0.039, so the leave-one-out baseline is 0.970 and the split-half ceiling is 0.983. `diverse` keeps compounds whose change is at least `diverse_null_multiple` (1.5) times the control-vs-control noise and that point different ways: Panobinostat, Tacedinaline, and NVP-BSK805, pairwise shift 0.46, baseline 0.560, split-half 0.924.

`context_ratios` is the in-context sweep. The last ratio is the headline. A larger ratio uses more context cells and fewer query cells, because the public window ties the two together. Headline ratio 0.4 is 333 context cells and 179 query cells. The result records both counts. Reordering matters because the leading part of the window is the prompt and cannot attend to the cells after it.

Each window is scored four ways:

- `sample` — one seeded draw from the negative binomial `mode=predict` returns.
- `mean` — that distribution's mean. It is dense, so a cell-level rank test calls almost every gene.
- `context_prior` — the observed context cells, wrapped to the query length.
- `context` — those cells tilted by the model's query-versus-context composition ratio (`context_beta`).

The same headline query is also predicted with the context swapped, reordered (`shuffle_seed`), and replaced by untreated cells.

Deltas are mean log1p(count), treated minus those same untreated cells. Log2 fold changes add `pseudocount` to both means.

## Baseline draw

`results/20261130T133917-0500.json`. `results/20261130T140727-0500.json` reproduces it. One cohort, one seeded draw, headline ratio 0.4.

| | STACK | other-compound baseline |
| --- | ---: | ---: |
| Pearson delta | 0.490 | 0.970 |
| Discrimination | 0.667 | 0.333 |
| Spearman log fold change, significant genes | 0.782 | |
| PR-AUC | 0.396 | |
| DE overlap | 0.493 | |
| DE-count Spearman | 0.500 | |

In-context gain from the smallest context (154 cells) to the largest is +0.008 Pearson. Swapping the compound, reordering the same cells, or replacing the context with untreated cells each moves the mean profile by about 0.007 (`1 - cosine`). Pearson stays at 0.49 in all three cases. The draw calls about 8,150 genes significant, against about 2,600–2,800 in the data.

Two generation folders already in the repo, scored only as a context shift (same query cells, different context): cortical organoid age shift 0.056, previous sci-Plex generation shift 0.008. The organoid files are not a perturbation screen.

## Frozen checkpoint, four readouts

`results/20261130T145951-0500.json`, adapter unset. Sample on the three HDACs matches the baseline draw (0.491 against 0.490), so the comparison is the same cells. Do not quote `results/20261130T144912-0500.json` for this table. That earlier file uses a different diverse cohort (A549, 72 h, (+)-JQ1, Mocetinostat, Decitabine) and its HDAC context readout is 0.822, not 0.978.

| Cohort | Readout | Pearson delta | Baseline | Split-half | PR-AUC | DE overlap | Removed shift |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 HDACs | sample | 0.491 | 0.970 | 0.983 | 0.398 | 0.492 | 0.008 |
| 3 HDACs | context_prior | 0.978 | 0.970 | 0.983 | 0.879 | 0.771 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.437 | 0.560 | 0.924 | 0.184 | 0.248 | 0.008 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.560 | 0.924 | 0.577 | 0.487 | 0.083 |

On the HDACs, copying the context cells beats the other-drug baseline and sits on the split-half ceiling. Significant genes fall from about 8,100 on the draw to about 2,500–2,800, against about 2,600–2,800 real. `context` and `context_prior` match to three decimals, so the pretrained composition ratio is not moving the answer. The gain is reading the cells the benchmark already puts in the window.

The draw does not use that context. Swapping or removing it moves the profile by about 0.008, and the in-context gain stays about +0.009. On the diverse cohort the other-drug baseline is 0.560, the draw scores 0.437 and still calls about 8,200 genes, and the context-cell readout scores 0.883 with a swap shift of 0.139. `mean` is below the draw on both cohorts (Pearson 0.423 and 0.376) because the dense mean makes almost all 15,012 genes look significant.

## How to read a row

Closer to 1 is better for the six perturbation metrics.

- `pearson_delta_mean` — predicted and real expression change, gene by gene.
- `discrimination_mean` — prediction closer to the right compound than to the others in the run. With three compounds this is a coarse rank.
- `spearman_lfc_sig_mean` — fold changes agree on genes the data calls significant (FDR below `fdr_threshold`).
- `pr_auc_mean` — those genes rank at the top by predicted FDR.
- `de_overlap_mean` — significant-gene lists match, ordered by absolute fold change. `de_overlap_k: null` uses the whole list.
- `de_spearman_sig` — compounds that move many genes in the data also move many in the prediction.

`icl_gain` is headline Pearson minus Pearson at the first context ratio. `swapped_shift`, `shuffled_shift`, and `removed_shift` are `1 - cosine` of the mean log1p profiles. `baseline_pearson_delta` is the Pearson from guessing each compound's change from the other compounds' real changes. A blank cell in `compare` is an undefined correlation.

## Architecture

LoRA on the last two cross-cell attentions (`gene_attn` in layers 7 and 8: qkv and proj, rank 8, alpha 16), plus a residual from the mean context embedding onto the query logits. The residual is rank 16 with a zero-initialized up-projection, so an untrained adapter reproduces the checkpoint. Everything else stays frozen: 217,806,513 frozen, 419,408 trainable.

The loss is a negative-binomial likelihood on held-out treated cells, a log1p-delta cosine, and a margin (`swap_margin` 0.2) that a swapped context must score worse. Weights are 1.0 each. Learning rate 1e-4, weight decay 0.01, gradient clip 1.0, seed 0. Compounds that appear in either cohort above are held out of training.

## Training

`python -m stack_benchmark train --steps 200` ran to completion. The loss is noisy. Step 1 was 1.484 (IOX2), the lowest step was 0.681, the last ten steps average about 0.83, and step 200 was 0.914 (EED226). Checkpoints overwrite `stack_benchmark/models/cpu_adapter.pt` every 50 steps, so the file is the step-200 weights: 1.6 MB, 11 tensors, all finite. The LoRA B matrices and the residual's last layer started at zero and are nonzero. The five benchmark compounds do not appear in any training step. The published checkpoint stays downloaded under `models/` and is not committed. The adapter is.

## Adapter results

`results/20261130T165320-0500.json`, with `stack.adapter` set to that file. `context_prior` is unchanged, which is the check that the comparison is the same cells.

| Cohort | Readout | Frozen Pearson | Adapter Pearson | Baseline | Removed shift |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 HDACs | sample | 0.491 | 0.608 | 0.970 | 0.008 → 0.024 |
| 3 HDACs | mean | 0.423 | 0.509 | 0.970 | ~0 |
| 3 HDACs | context_prior | 0.978 | 0.978 | 0.970 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.437 | 0.574 | 0.560 | 0.008 → 0.023 |
| Panobinostat / Tacedinaline / NVP-BSK805 | mean | 0.376 | 0.510 | 0.560 | ~0 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.883 | 0.560 | 0.083 |

The draw moves toward the real expression change on both cohorts, and swapping or removing context moves it about three times as far. That is not a pass on the hard cohort. On the HDACs the draw goes 0.491 → 0.608, still well under the other-drug baseline of 0.970 and under the split-half ceiling of 0.983. On the diverse cohort 0.437 → 0.574 is only just above the baseline of 0.560. Discrimination of the draw stays 0.667. `icl_gain` on the sample readout stays small and gets smaller: about +0.009 → +0.005 on the HDACs, and +0.008 → +0.002 on the diverse cohort. Removing context still only shifts the mean profile by about 0.024. Significant genes on the draw fall from about 8,150 to about 6,900 (6,888 / 6,903 / 7,001 on the three HDACs), against 2,607 / 2,732 / 2,823 real. The tilted `context` readout is worse than leaving the cells alone: 0.978 → 0.948 on the HDACs and 0.883 → 0.819 on the diverse cohort, while `context_prior` stays at 0.978 and 0.883. A forward is 1.3–1.7 s on the machine that produced the table.

`python -m stack_benchmark train --steps 200` was run again and overwrote `models/cpu_adapter.pt`. `results/20261215T200522-0500.json` scores that file. `context_prior` is again 0.978 and 0.883.

| Cohort | Readout | Pearson delta | Baseline | Removed shift |
| --- | --- | ---: | ---: | ---: |
| 3 HDACs | sample | 0.607 | 0.970 | 0.008 → 0.025 |
| 3 HDACs | mean | 0.495 | 0.970 | ~0 |
| 3 HDACs | context_prior | 0.978 | 0.970 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.572 | 0.560 | 0.008 → 0.024 |
| Panobinostat / Tacedinaline / NVP-BSK805 | mean | 0.494 | 0.560 | ~0 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.560 | 0.083 |

Step 1 loss was 1.4836 (IOX2), the lowest step was 0.6823, the last ten steps average 0.823, and step 200 was 0.9282 (EED226). On the HDACs the draw is 0.607, removing context shifts it by 0.025, and the draw calls 7,083 / 7,078 / 7,073 genes significant against 2,607 / 2,732 / 2,823 real. Discrimination stays 0.667. On the diverse cohort the draw is 0.572, just above the baseline of 0.560, and removing context shifts it by 0.024. The tilted `context` readout is 0.952 on the HDACs and 0.819 on the diverse cohort. Sample `icl_gain` is +0.009 on the HDACs and +0.006 on the diverse cohort.
