# STACK benchmark

One command scores the published STACK checkpoint. A second command lines the saved runs up so you can see whether a later change helped.

The perturbation numbers are the six metrics in Tahoe's [Rhaister](https://huggingface.co/tahoebio/Rhaister) `rhaister/state_metrics.py`, the State paper set (Adduri et al. 2025, Figure 2). The context numbers ask whether in-context learning is doing anything.

```bash
python -m stack_benchmark run
python -m stack_benchmark compare
```

Run both from the repo root, with this repo's environment. `run` reads `stack_benchmark/config.yaml`, writes `stack_benchmark/results/<timestamp>.json`, and prints where it put it. `compare` prints one row per saved file, oldest first.

## What a run does

The checkpoint's window length decides how many cells are used. sci-Plex is scored within one cell line: the query is untreated cells, the context is other cells of one compound at one dose, and the truth is held-out cells of that same compound. Every compound with enough cells is ranked by how far its expression sits from the untreated cells, and the run keeps the strongest compounds at the dose where those changes are largest. A compound with a lot of cells and no expression change is not selected. Names and doses are not fixed in the code. Change `max_perturbations`, or set `cell_line`, `time`, or `dose`, in the config to hold the cohort still.

`context_ratios` is the in-context sweep. The last ratio is the headline row. A larger ratio puts more cells in the context and fewer in the query, because the public prediction window ties the two together. The result records both counts.

At the headline ratio the same query is predicted three more ways: context swapped with the next compound, the same context cells reordered with `shuffle_seed`, and context replaced by untreated cells. Reordering matters because the leading part of the window is the prompt and cannot attend to the cells after it.

Predictions are one seeded draw from the negative binomial that `mode=predict` returns. The same seed gives the same draw. Deltas are mean log1p(count), treated minus those same untreated cells. That is the scale STACK reconstructs. Log2 fold changes add `pseudocount` to both means. A draw is noisier than a real cell, so the model often calls more genes significant than the data does.

## How to read a row

Closer to 1 is better for the six perturbation metrics.

- `pearson_delta_mean` — the predicted expression change matches the real change, gene by gene.
- `discrimination_mean` — the prediction is closer to the right compound than to the other compounds in the run. With only a few compounds this is a coarse rank.
- `spearman_lfc_sig_mean` — fold changes agree on the genes the real test calls significant (FDR below `fdr_threshold`).
- `pr_auc_mean` — those genes rank at the top when scored by the predicted FDR.
- `de_overlap_mean` — the significant-gene lists match, ordered by absolute fold change. `de_overlap_k: null` uses the whole list.
- `de_spearman_sig` — compounds that move many genes in the data also move many genes in the prediction. One number for the whole run.

`icl_gain` is headline Pearson minus the Pearson at the first context ratio. Positive means a bigger context improved the expression-change prediction. `swapped_shift`, `shuffled_shift`, and `removed_shift` are `1 - cosine` of the mean log1p profiles. 0 means the rewritten cells did not move. `baseline_pearson_delta` is the Pearson you get by guessing each compound's change from the other compounds' real changes, with no model.

`existing_generations` scores generation files already in the repo, when every file in a directory is the same cells under a different context. That is a context shift only. The cortical organoid files are not a perturbation screen.

A blank cell in `compare` is an undefined correlation, for example a fold-change Spearman with no significant genes.
