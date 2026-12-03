# STACK benchmark

Scores the published STACK checkpoint and saves each run so a later change can be compared. Nothing in `src/stack` is modified, and this branch does not train.

```bash
python -m stack_benchmark run
python -m stack_benchmark compare
```

Run both from the repo root. `run` reads `stack_benchmark/config.yaml` and writes `stack_benchmark/results/<timestamp>.json`. `compare` prints one row per saved file, oldest first.

The six perturbation metrics are the State-paper set in Tahoe's [Rhaister](https://huggingface.co/tahoebio/Rhaister) `rhaister/state_metrics.py` (Adduri et al. 2025, Figure 2). The context numbers ask whether in-context learning is doing anything.

## Results

sci-Plex3, one cell line. The checkpoint window is 512 cells. The query is untreated cells, the context is other cells of one compound, and the truth is held-out cells of that compound. The cohort is whichever dose has the strongest expression changes among compounds that fill the window: MCF7, 24 h, 10 µM, Panobinostat, Pracinostat, and Abexinostat. Their real deltas correlate at about 0.97, so telling them apart is a weak test and the other-compound baseline is high. Numbers below are `results/20261130T133917-0500.json`. `results/20261130T140727-0500.json` reproduces them.

Headline context ratio 0.4 (333 context cells, 179 query cells). Predictions are one seeded draw from the negative binomial that `mode=predict` returns.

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

## What a run does

Cell line, time, dose, and compound names come from the screen. A compound with many cells and no expression change is skipped. `max_perturbations`, `cell_line`, `time`, and `dose` in the config hold the cohort still.

`context_ratios` is the in-context sweep. The last ratio is the headline. A larger ratio uses more context cells and fewer query cells, because the public window ties the two together. The result records both counts. At the headline ratio the same query is also predicted with the context swapped, reordered (`shuffle_seed`), and replaced by untreated cells. Reordering matters because the leading part of the window is the prompt and cannot attend to the cells after it.

Deltas are mean log1p(count), treated minus those same untreated cells. Log2 fold changes add `pseudocount` to both means.

## How to read a row

Closer to 1 is better for the six perturbation metrics.

- `pearson_delta_mean` — predicted and real expression change, gene by gene.
- `discrimination_mean` — prediction closer to the right compound than to the others in the run. With three compounds this is a coarse rank.
- `spearman_lfc_sig_mean` — fold changes agree on genes the data calls significant (FDR below `fdr_threshold`).
- `pr_auc_mean` — those genes rank at the top by predicted FDR.
- `de_overlap_mean` — significant-gene lists match, ordered by absolute fold change. `de_overlap_k: null` uses the whole list.
- `de_spearman_sig` — compounds that move many genes in the data also move many in the prediction.

`icl_gain` is headline Pearson minus Pearson at the first context ratio. `swapped_shift`, `shuffled_shift`, and `removed_shift` are `1 - cosine` of the mean log1p profiles. `baseline_pearson_delta` is the Pearson from guessing each compound's change from the other compounds' real changes. A blank cell in `compare` is an undefined correlation.
