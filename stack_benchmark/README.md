# STACK benchmark

One command scores a STACK checkpoint. A second lines the saved runs up. A third installs a small CPU adapter and, only if you pass a step count, trains it.

The perturbation numbers are the six metrics in Tahoe's [Rhaister](https://huggingface.co/tahoebio/Rhaister) `rhaister/state_metrics.py`, the State paper set (Adduri et al. 2025, Figure 2). The context numbers ask whether the prediction depends on the cells in the window.

```bash
python -m stack_benchmark run
python -m stack_benchmark compare
python -m stack_benchmark train            # freeze split only, no step
python -m stack_benchmark train --steps 200
```

Run these from the repo root, with this repo's environment. `run` reads `stack_benchmark/config.yaml` and writes `stack_benchmark/results/<timestamp>.json`. `compare` prints one row per cohort and readout, oldest first.

## What a run does

sci-Plex is scored within one cell line. The query is untreated cells, the context is cells of one compound, and the truth is held-out cells of that compound. Compounds and doses come from the screen, not from a fixed list.

`selections` keeps two cohorts. `strongest` is the dose whose largest expression changes are biggest. On this file that is MCF7, 24 h, 10 µM, the HDAC inhibitors Panobinostat, Pracinostat, and Abexinostat. Their real deltas correlate about 0.97, so the leave-one-out baseline is 0.970 and is an easy bar. `diverse` keeps compounds whose change is at least `diverse_null_multiple` (1.5) times the control-vs-control noise, chosen to point different ways. That cohort is Panobinostat, Tacedinaline, and NVP-BSK805, pairwise shift 0.46, and the same baseline falls to 0.560.

`context_ratios` is the in-context sweep. The last ratio is the headline. A larger ratio uses more context cells and fewer query cells, because the public window ties the two together.

Each window is scored four ways:

- `sample` — one seeded draw from the negative binomial `mode=predict` returns.
- `mean` — that distribution's mean. It is dense, so a cell-level rank test calls almost every gene.
- `context_prior` — the observed context cells, wrapped to the query length. Zeros stay zeros.
- `context` — those cells tilted by the model's query-versus-context composition ratio (`context_beta`).

The same headline query is also predicted with the context swapped, reordered (`shuffle_seed`), and replaced by untreated cells.

## Results

Headline ratio 0.4 (333 context cells, 179 query cells). The 1:39 PM ET file is the original sample protocol. The 2:59 PM ET file is the four readouts on both cohorts. Sample on the three HDACs matches the earlier run (0.491 against 0.490), so the comparison is the same cells.

| Cohort | Readout | Pearson delta | Baseline | Split-half | PR-AUC | DE overlap | Removed shift |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 HDACs | sample | 0.491 | 0.970 | 0.983 | 0.398 | 0.492 | 0.008 |
| 3 HDACs | context_prior | 0.978 | 0.970 | 0.983 | 0.879 | 0.771 | 0.161 |
| Panobinostat / Tacedinaline / NVP-BSK805 | sample | 0.437 | 0.560 | 0.924 | 0.184 | 0.248 | 0.008 |
| Panobinostat / Tacedinaline / NVP-BSK805 | context_prior | 0.883 | 0.560 | 0.924 | 0.577 | 0.487 | 0.083 |

On the HDACs the context-cell readout beats the other-drug baseline and sits on the split-half ceiling. Significant genes fall from about 8,100 on the draw to about 2,500–2,800, against about 2,600–2,800 real. `context` and `context_prior` match to three decimals, so the pretrained composition ratio is not adding anything. The gain is reading the cells the benchmark already puts in the window.

The draw does not. Swapping or removing context still moves it by about 0.008, and ICL gain stays about +0.009. That is the frozen checkpoint. The diverse cohort is the one where this matters: the other-drug baseline is only 0.560, the draw scores 0.437 and still calls about 8,200 genes, and the context-cell readout scores 0.883 with a swap shift of 0.139. `mean` is worse than the draw on both cohorts (Pearson 0.423 and 0.376) because the dense mean makes almost all 15,012 genes look significant.

## Training

The adapter is LoRA on the last two cross-cell attentions plus a zero-initialized residual from the mean context embedding to the query logits. Everything else stays frozen: 217,806,513 frozen, 419,408 trainable. The loss is a negative-binomial likelihood on held-out treated cells, a log1p-delta cosine, and a margin that a swapped context must match worse. Compounds that appear in either cohort above are held out.

```bash
python -m stack_benchmark train --steps 200
```

That writes `stack_benchmark/models/cpu_adapter.pt`. Set `stack.adapter` to `models/cpu_adapter.pt` and run `python -m stack_benchmark run` again. `compare` will add the new rows. The `sample` row is the one that says whether the weights learned the context. A forward is 1.3–1.7 s on the machine that produced the table, so 200 steps (two windows each, plus a short backward through the unfrozen layers) is on the order of half an hour. That run has not been started.

`python -m stack_benchmark train` with no `--steps` prints the freeze split and exits.
