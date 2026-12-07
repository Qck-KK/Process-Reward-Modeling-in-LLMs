# Lightweight PRM Reward Heads on a Frozen Encoder

> **Updated 2026-12-01** after the 2026-11 re-runs: GSM8K Best-of-N re-scored on
> the re-graded labels (step 1), and all frozen heads, frozen-head ablations and
> the LoRA arm retrained on a question-grouped split (step 3). On the grouped
> split the LoRA arm needed gradient clipping (a deviation from its reported
> settings; see the LoRA section). Every new number is taken from the run outputs
> recorded in `KAGGLE_RUNS.md` (tables: `kaggle_runs/step1/results_tables.md`,
> `kaggle_runs/step3_local/results_tables.md`,
> `kaggle_runs/step3_local/results_ablations.md`). Original-split numbers that
> are still quoted keep their overlap marker.

Trains six lightweight reward heads on top of a frozen Qwen2.5-0.5B step encoder
with the PQM comparative ranking loss, and asks which head architecture is worth
the parameters. The heads split into pointwise (`linear`, `mlp`) and contextual
(`cnn`, `gru`, `attention`), plus `attention_pe`, an order-aware variant added
after the perturbation analysis, and causal variants of the four contextual heads.

The anchor is *Process Reward Model with Q-Value Rankings* (PQM, Li & Li).
This repository reuses PQM's loss and its Math-Shepherd training corpus, but
deviates in two ways that matter: it freezes a 0.5B encoder where PQM fine-tunes
a 7B one, and it adds an architecture axis that PQM never ablates. A LoRA arm
tests what the first deviation costs.

**Main finding.** LoRA markedly improves within-question discrimination on GSM8K:
within-question ROC-AUC 0.68–0.74 for LoRA retrained on the grouped split
(three seeds; 0.70–0.74 for the single original-split run), against 0.55–0.60
for the frozen heads retrained on the grouped split and scored on the same
512-token truncation. On the grouped split LoRA's PRM-weighted votes beat
majority voting at N = 4 and N = 8 in all three seeds, after Holm correction in
the combined family of the 36 frozen and 6 LoRA selectors; at N = 16 seven of
the nine seed × aggregation votes still do. The grouped-split LoRA runs needed
gradient clipping: two runs with the reported settings became unstable
mid-epoch. No frozen head beats majority voting at N ≥ 8, whether trained on the
original split or on the question-grouped one.

Intervals are 95% paired bootstrap intervals (trajectory-level for step metrics,
question-level for Best-of-N), 20,000 resamples for every re-run number (2,000
for the numbers not re-run, which floors a p-value at about 0.001), and
"significant" means significant after Holm correction within the stated family.

## The validation split shared its questions with training

The reported split held out 1% of Math-Shepherd *rows*. Math-Shepherd has many
trajectories per question, and on the original files 4,109 of the 4,110
validation questions also occur in training: 4,446 of the 4,447 validation rows
(99.98%) share their question with a training row (`prepare_data.py overlap`).
Held-out step metrics on that split measure new solutions of seen questions,
and the development loss that chose learning rates and early-stopping epochs
was computed on it too.

The heads were therefore retrained on a split grouped by question
(`prepare_data.py split`, the default now: seeded hash of the normalised
question, val_fraction 0.01, seed 42): 439,988 training rows from 44,712
questions and 4,667 validation rows from 477 questions, no question shared.
The parser rejects 116 training rows (the same 114 + 2 records rejected before),
leaving 439,872. No trajectory was re-encoded: the old caches were regrouped
into the new split (`kaggle_runs/step3_local/reshard.py`), after checking that
every new row maps to exactly one old cache row (all 439,872 + 4,667 mapped) and
that the old embeddings agree with a fresh encoding (see
[Reproduction notes](#reproduction-notes)). Held-out metrics below use the
held-out half of the new validation set: 2,333 trajectories, 13,196 steps.

The overlap mainly inflated the larger heads:

| head | params | grouped val ROC-AUC [95% CI] | old (overlapping) val |
|---|---|---|---|
| `gru` | 788k | **0.8090** [0.7924, 0.8251] | 0.8527 |
| `attention` | 6.43M | 0.8003 [0.7825, 0.8176] | 0.8692 |
| `cnn` | 394k | 0.7970 [0.7805, 0.8131] | 0.8486 |
| `attention_pe` | 6.43M | 0.7914 [0.7735, 0.8086] | 0.8651 |
| `mlp` | 263k | 0.7885 [0.7728, 0.8040] | 0.8374 |
| `linear` | 897 | 0.7690 [0.7530, 0.7845] | 0.7672 |
| *position-only baseline* | 0 | *0.6394* | *0.6313* |
| *majority baseline* | 0 | *0.5000* | *0.5000* |

`linear` is unchanged; every other head loses 0.044–0.074, the two 6.4M-parameter
attention heads the most. The same holds for whole Math-Shepherd solutions
scored by their minimum step (agg = min): `linear` 0.7133 (old 0.7158), the other
heads 0.758–0.784 (old 0.821–0.865).

## What the experiments found

**Contextual heads still beat pointwise ones on held-out steps, by less.** On the
grouped split 8 of the 15 pairwise differences are significant: `linear` is
below all five other heads, `mlp` is below `cnn` and `gru`, and `gru` is above
`attention_pe`. `gru`, `attention` and `cnn` cannot be told apart. The old claim
that `attention` leads does not survive; `gru` has the highest point estimate.
All heads stay well above the position-only baseline, so the frozen
representation carries step-correctness signal and not just step position.

**Reading future steps still accounts for part of the advantage.** The encoder
is causal, but a bidirectional head re-introduces access to later steps. Scoring
step *t* from the first *t* embeddings only (the setting any online early-exit
policy faces), on the grouped split:

| head | causal-prefix ROC-AUC [95% CI] | penalty vs full trajectory |
|---|---|---|
| `gru` | 0.7920 [0.7772, 0.8062] | −0.0169 |
| `mlp` | 0.7885 [0.7728, 0.8040] | 0.0000 |
| `attention_pe` | 0.7722 [0.7558, 0.7882] | −0.0192 |
| `linear` | 0.7690 [0.7530, 0.7845] | 0.0000 |
| `attention` | 0.7604 [0.7424, 0.7777] | −0.0399 |
| `cnn` | 0.7501 [0.7352, 0.7645] | −0.0469 |

10 of the 15 pairwise comparisons are significant. Under prefix scoring the
263k-parameter `mlp` is indistinguishable from `gru`, and `cnn` falls below
`linear`. The exactly-zero penalty for the pointwise heads is an invariant,
asserted in the test suite.

**Training the heads causally helps only `cnn`.** Each causal head, trained under
the same protocol, against its bidirectional counterpart scored on prefixes
(Holm within the four pairs):

| pair | prefix | causal | causal − prefix [95% CI] | p_Holm |
|---|---|---|---|---|
| `cnn_causal` vs `cnn` | 0.7501 | 0.7916 | **+0.0415** [+0.0334, +0.0497] | 0.0004 |
| `attention_causal` vs `attention` | 0.7604 | 0.7700 | +0.0095 [−0.0010, +0.0199] | 0.215 |
| `attention_pe_causal` vs `attention_pe` | 0.7722 | 0.7746 | +0.0024 [−0.0084, +0.0134] | 1.0 |
| `gru_causal` vs `gru` | 0.7920 | 0.7900 | −0.0020 [−0.0103, +0.0063] | 1.0 |

**Frozen heads judge Math-Shepherd solutions, not GSM8K ones.** On Qwen's own
GSM8K candidates (agg = min, 10,552 scored candidates), the grouped-split heads
reach ROC-AUC 0.645–0.721 pooled across questions and 0.561–0.615 within
questions (mean per-question AUC over 822 questions, the ranking Best-of-N
uses), with `linear` the best on both. The heads trained on the original split
gave 0.630–0.728 and 0.577–0.616, so fixing the split did not improve transfer.

**No frozen head beats majority voting at Best-of-N for N ≥ 8.** Reranking 16
candidates per GSM8K test question sampled from Qwen2.5-0.5B-Instruct
(temperature 0.7, top-p 0.95; 1,319 questions), graded with the corrected
answer parser:

| selector | BoN@4 | BoN@8 | BoN@16 |
|---|---|---|---|
| oracle (any candidate correct) | 0.574 | 0.687 | 0.7847 [0.7627, 0.8067] |
| **majority voting** (no reward model) | **0.393** | **0.454** | **0.4958** [0.4685, 0.5224] |
| random selection | 0.317 | 0.322 | 0.3374 [0.3116, 0.3632] |

Each run has 36 frozen selectors (6 heads × 3 aggregations {min, mean, last} ×
{highest score, PRM-weighted vote}), Holm-corrected within the run. Counts of
selectors significantly better / worse than majority voting at N = 4 / 8 / 16:

| run | better | worse |
|---|---|---|
| PQM, `lr=1e-4`, original split | 2 / 0 / 0 | 25 / 30 / 28 |
| PQM, `lr=3e-5`, original split | 2 / 0 / 0 | 24 / 31 / 24 |
| BCE, original split (18 selectors) | 9 / 5 / 0 | 9 / 9 / 9 |
| PQM, `lr=1e-4`, **grouped split** | 0 / 0 / 0 | 30 / 36 / 30 |
| causal heads, **grouped split** (24 selectors) | 0 / 0 / 0 | 24 / 24 / 24 |
| PQM, `lr=3e-5`, **grouped split** | 1 / 0 / 0 | 28 / 33 / 28 |
| BCE, **grouped split** (18 selectors) | 9 / 7 / 0 | 9 / 9 / 9 |

The best frozen selector at N = 16 on the original split was `attention`
PRM-weighted voting, at 0.5080 (last, +0.012 [−0.002, +0.026]) and 0.5072 (mean,
+0.011 [−0.002, +0.025]), both p_Holm 0.785. On the grouped split the best are
`mlp` and `cnn` mean-aggregated weighted votes at 0.485 (−0.011, p_Holm 0.275).
Taking the single highest-scoring candidate is always far worse than letting the
reward reweight a vote (−0.11 to −0.18 at N = 16).

**Unfreezing the encoder is what changes that.** LoRA (r=16 on q/k/v/o, one
pass over the 440k training trajectories) with the same linear value head,
`lr=1e-4`, constant learning rate, batch 4; seed 42 on the original split,
seeds 42, 43 and 44 on the grouped split.

*Training on the grouped split needed gradient clipping.* Two runs with exactly
the reported settings became unstable mid-epoch: the training loss rose from
about 2.2 to about 3.1 (from batch ~74,300 in the first run and ~40,800 in the
second, of 109,968) and did not come back, and both LoRA heads ended
significantly *below* frozen `linear` on the held-out step metric (ROC-AUC
0.6827 and 0.7431 against 0.7690). The original-split run had shown the same
kind of jump (batches 90,000–100,000) but recovered before the end of its epoch.
The grouped-split numbers below come from three runs (seeds 42, 43, 44) with
`--max_grad_norm 1.0`, everything else unchanged. The pre-clipping gradient
norm is typically 60–250 (maximum 603, 519 and 1,395 in the three runs), so this
clips almost every step (109,919 of 109,968 in each): in effect it normalises
every update, not just the occasional spike. All three were stable: after the
first 8,000 batches the logged loss stayed within 2.04–2.56 (epoch means 2.2709,
2.2684, 2.2888). The two unstable runs are kept under
`kaggle_runs/step3_local/results/eval/results_ablations/lora_run{1_diverged,2_unstable}/`.

On GSM8K, LoRA is the configuration whose within-question ROC-AUC is clearly
higher. Grouped split, seeds 42 / 43 / 44: min 0.6772 / 0.6964 / 0.6811,
mean 0.7109 / 0.7130 / 0.7068, last 0.7333 / 0.7408 / 0.7347 (original split,
one run: 0.6957, 0.7226, 0.7424). The frozen heads retrained on the grouped split
give 0.545–0.604 over all six heads and the same three aggregations, scored on a
cache truncated at 512 tokens like the LoRA cache (0.559–0.615 on the older
frozen cache, which keeps more steps of long candidates; see Reproduction notes),
and the original-split frozen runs 0.574–0.619. LoRA's pooled ROC-AUC is
0.799–0.834 (original split 0.821–0.844).

That turns into a Best-of-N gain when there are few candidates. LoRA
PRM-weighted voting against majority voting on the grouped split, difference in
accuracy points with the p_Holm of the combined family (the 36 frozen selectors
on the 512-token cache plus that seed's 6 LoRA selectors):

| seed | aggregation | BoN@4 | BoN@8 | BoN@16 |
|---|---|---|---|---|
| 42 | last | +4.7, 0.0042 | +2.9, 0.0042 | +2.7, 0.0060 |
| 42 | mean | +3.9, 0.0042 | +2.1, 0.0042 | +1.4, 0.1041 |
| 42 | min | +3.6, 0.0042 | +2.0, 0.0042 | +2.0, 0.0623 |
| 43 | last | +4.7, 0.0042 | +2.8, 0.0042 | +2.7, 0.0088 |
| 43 | mean | +4.1, 0.0042 | +2.6, 0.0042 | +3.0, 0.0042 |
| 43 | min | +3.8, 0.0042 | +2.3, 0.0042 | +2.3, 0.0318 |
| 44 | last | +5.0, 0.0042 | +3.2, 0.0042 | +3.0, 0.0042 |
| 44 | mean | +4.2, 0.0042 | +2.5, 0.0042 | +3.1, 0.0042 |
| 44 | min | +3.7, 0.0042 | +2.7, 0.0042 | +2.4, 0.0336 |
| original split (one run) | all three | +3.9 to +4.8, 0.0042 | +2.4 to +2.9, 0.0042 | +1.6 to +2.1, 0.175–0.257 |

(Majority voting is 0.393 / 0.454 / 0.496. Seed 42 accuracies: last 0.440 /
0.484 / 0.523, mean 0.432 / 0.476 / 0.509, min 0.429 / 0.475 / 0.516. The
original-split family used the older frozen cache.) All nine seed ×
aggregation weighted votes beat majority voting at N = 4 and N = 8 in the
combined family, and seven of nine at N = 16 (seed 42's mean and min are not
significant). Taking the single highest-scoring candidate helps only at small
N, the same in all seeds: argmax with mean or last aggregation beats majority at
N = 4 (+2.3 to +3.8), and argmax with min aggregation is significantly worse at
N = 8 and N = 16 (−3.6 to −8.1). So the claim is: LoRA beats majority voting at
N ≤ 8 by weighted voting, robustly across seeds, and mostly at N = 16 too.

Caveats on this arm: it is not compute-matched (one pass against the frozen arms'
up to 30 epochs), and on the grouped split it uses gradient clipping that the
frozen heads and the original-split LoRA run did not. Its GSM8K numbers do not
use the validation set, but the LoRA-vs-frozen step-level comparison below does.

Grouped split (held-out half of the new validation set, 2,333 trajectories,
13,196 steps, bootstrap 20,000, Holm over the 10 pairs of these five arms):

| comparison | ROC-AUC difference [95% CI], p_Holm | AP difference, p_Holm |
|---|---|---|
| LoRA s42 vs frozen linear | **+0.0518** [+0.0370, +0.0667], 0.0010 | +0.0405, 0.0010 |
| LoRA s43 vs frozen linear | **+0.0529** [+0.0385, +0.0673], 0.0010 | +0.0578, 0.0010 |
| LoRA s44 vs frozen linear | **+0.0398** [+0.0250, +0.0544], 0.0010 | +0.0344, 0.0112 |
| LoRA s42 vs frozen attention | **+0.0204** [+0.0056, +0.0353], 0.0405 | +0.0135, 0.6549 |
| LoRA s43 vs frozen attention | **+0.0216** [+0.0073, +0.0360], 0.0120 | +0.0307, 0.0168 |
| LoRA s44 vs frozen attention | +0.0085 [−0.0061, +0.0228], 0.5120 | +0.0074, 0.7352 |
| original split (one run), LoRA vs frozen linear / attention | +0.0779 [+0.0636, +0.0927] / −0.0241 [−0.0356, −0.0130] | – |

(Step ROC-AUC: LoRA 0.8208 / 0.8219 / 0.8088 for seeds 42 / 43 / 44, frozen
linear 0.7690, frozen attention 0.8003. No pair of LoRA seeds differs after
Holm on ROC-AUC (p_Holm 0.0896–0.8470). The original-split row is affected by
the train/val question overlap.) On the grouped split LoRA beats frozen
`linear` in every seed; its lead over frozen `attention` is significant in two
of three seeds. On the original split it was behind `attention`.

What limits a frozen-encoder PRM here is the frozen representation, not the
head placed on it: better step metrics on frozen features did not buy Best-of-N,
while adapting the encoder did.

**The PQM ranking loss does not beat pointwise BCE here.** Retrained on the
grouped split (held-out half of the new validation set, 2,333 trajectories,
bootstrap 20,000, Holm within each head):

| head | PQM − BCE, ROC-AUC [95% CI], p_Holm | PQM − BCE, AP, p_Holm | original split, ROC-AUC |
|---|---|---|---|
| `linear` | −0.0114 [−0.0158, −0.0069], 0.0003 | −0.0129, 0.0003 | −0.0117 |
| `mlp` | −0.0101 [−0.0176, −0.0024], 0.0208 | −0.0187, 0.0003 | −0.0151 |
| `attention` | −0.0048 [−0.0126, +0.0031], 0.2330 (n.s.) | −0.0177, 0.0030 | +0.0008 (n.s.) |

On GSM8K Best-of-N the BCE heads are again the only frozen run with selectors
above majority voting (9 at N = 4, 7 at N = 8, none at N = 16; the best at
N = 16 is `attention` min weighted vote, 0.507, +1.1, p_Holm 0.340). This is the
opposite of the anchor paper's central claim, in a setting that differs from
it in the two ways named above, so it bounds rather than refutes that claim.

**Learning rate, margin and seeds**, retrained on the grouped split (same
evaluation; full tables in `kaggle_runs/step3_local/results_ablations.md`).

* *Learning rate.* Against `1e-4`, `3e-5` is significantly better for `mlp`
  (+0.0086, p_Holm 0.004) and `cnn` (+0.0095, p_Holm 0.006), significantly worse
  for `linear` (−0.0026, p_Holm 0.011), and not different for `gru`,
  `attention` and `attention_pe`. `3e-4` is not significantly different from
  `1e-4` for any head. `3e-5` reaches a lower development loss than `1e-4` for
  three of six heads (`mlp`, `cnn`, `attention_pe`), `3e-4` for one (`cnn`). On
  the original split `3e-4` had been worse for five of six heads; that does not
  survive the grouped split. The full `3e-5` evaluation
  (`kaggle_runs/step3_local/results/eval/results_final_lr3e-5/`) gives step
  ROC-AUC 0.766–0.811, GSM8K within-question ROC-AUC 0.584–0.616, and the same
  Best-of-N failure (table above).
* *Margin `zeta`.* Against the default 4, `zeta=2` is significantly worse for
  both heads tested (`linear` −0.0052, p_Holm 0.0006; `attention` −0.0109,
  p_Holm 0.009); `zeta=8` is not different (`linear` −0.0001, `attention`
  +0.0042, both n.s.). On the original split the significant cases were
  `linear` at `zeta=2` and `attention` at `zeta=8`.
* *Seeds* 42 / 43 / 44 for `attention`, `cnn`, `mlp`: step ROC-AUC ranges
  0.7952–0.8003, 0.7970–0.8028 and 0.7885–0.7947. Within each seed, `cnn` beats
  `mlp` significantly in all three (+0.008 to +0.010, p_Holm ≤ 0.039);
  `attention` is not significantly different from either in any seed. So the
  head ranking among these three is not stable beyond `cnn` > `mlp`.

## Figures

From the grouped-split run (held-out half of the new validation set, heads at
`lr=1e-4`), in `kaggle_runs/step3_local/results/eval/results_final/`.

**Label bias.** Error rate by relative step position and where the first error
falls -- the reason for the position-only baseline.

![Label position bias and first-error position](kaggle_runs/step3_local/results/eval/results_final/data_bias.png)

**Scores around the first error.** Mean standardised Q-value at offsets from
each trajectory's first error.

![Reward behaviour around the first error](kaggle_runs/step3_local/results/eval/results_final/first_error_boundary.png)

**Future-context sensitivity.** Mean absolute difference between full-trajectory
and causal-prefix scores; zero for the pointwise heads by construction.

![Future-context sensitivity](kaggle_runs/step3_local/results/eval/results_final/full_vs_causal_scores.png)

**Perturbations.** Change in held-out ROC-AUC when steps are reversed, swapped,
or masked.

![Deterministic perturbation sensitivity](kaggle_runs/step3_local/results/eval/results_final/perturbation_sensitivity.png)

**Offline pruning.** Safe step savings and error coverage against the
false-prune rate on clean trajectories, for causal-prefix scores.

![Pruning trade-off](kaggle_runs/step3_local/results/eval/results_final/pruning_tradeoff.png)

Training curves are in `.../results_final/{head}_loss_curve.png`, stratified
behaviour in `behavior_by_group.png` and detection delay in
`pruning_detection_delay.png`. The original-split figures remain in
`results_final/`.

## Causal heads

`reward_heads.py` has causal variants of every contextual head, selected by name
with `--head` in every script:

| head | change | parameters vs bidirectional |
|---|---|---|
| `gru_causal` | unidirectional GRU (`GRUHead(bidirectional=False)`) | fewer (one direction) |
| `cnn_causal` | convolutions left-padded by `kernel_size-1` | same |
| `attention_causal` | causal attention mask (step t attends to steps <= t) | same |
| `attention_pe_causal` | the same with sinusoidal positions | same |

The test suite checks that perturbing steps > t leaves every causal head's
output at steps <= t unchanged, that the bidirectional heads fail that check,
and that prefix scoring is a no-op for the causal heads. They were trained on the
grouped split under the main protocol (results above); on held-out steps they
reach 0.7700–0.7916 ROC-AUC, and every one of their 24 Best-of-N selectors is
significantly worse than majority voting at N = 4, 8 and 16.

```bash
python run_experiments.py --only causal causal_eval   # -> checkpoints/causal/, results_causal/
```

## Data parsing and what it invalidated

`dataset.py` originally split each Math-Shepherd solution on newlines and
labelled every line not ending in `+` or `-` as an incorrect step. A step can
span several lines -- most often the final `Step k: ...\n\n# Answer\n\n42` -- so
one labelled step became up to three, the extra ones marked wrong. On this
repository's data that made 13.5% of all error labels spurious and marked 17% of
fully correct trajectories as containing an error, with the fake errors placed
just before the final step. Steps are now the spans between `ки` markers in the
input and each label is the `+`/`-` that replaces its marker; a record whose
label text is not exactly its input with markers replaced is rejected (114 of
440,208 training and 2 of 4,447 validation records in the original split; the
same 116 records in the grouped one).

Every cache, checkpoint and result directory built before the fix is kept only
as a record, under `archive/` (`RESULTS_MAP.md`).

### Best-of-N answer grading

`prepare_data.py` originally extracted answers with `-?\d+`: the gold answer
after `####` stopped at the first comma (`1,200` → `1`), and a prediction took
the last digit run, so `26.00` became `00`. Checked against the official GSM8K
test set, 327 of 21,104 candidate labels (1.55%) were wrong, in 84 of 1,319
questions; 302 correct candidates had been marked wrong and 25 wrong ones marked
correct. The parser now reads the whole number and normalises it.
`prepare_data.py relabel` writes `data/gsm8k_qwen0.5b_bon16_relabeled.jsonl`
(old values kept as `*_v0`); the committed original file is left untouched.
Every Best-of-N and GSM8K single-solution number in this README uses the
re-graded labels. Under them majority voting gains 0.030 at N=16 (0.4655 →
0.4958). The pre-correction numbers, including the earlier claim that LoRA beats
majority voting at N=16 by +0.021 to +0.027 within its run, are superseded.

## Limitations

* **The LoRA arm is not stable with its reported settings.** On the grouped split
  two of two runs with `lr=1e-4`, a constant learning rate and no clipping
  became unstable mid-epoch; the reported grouped-split LoRA numbers use
  `--max_grad_norm 1.0`, which clips essentially every step; with it, three of
  three seeds were stable. Learning-rate schedules and other clipping thresholds
  were not tried, and the unclipped setting was run with seed 42 only. The arm is
  also not compute-matched. Its GSM8K results do not depend on the validation
  set; its step-level comparison with the frozen heads does.
* **All frozen-head ablations were re-run on the grouped split** (BCE, `zeta`,
  learning rate, seeds, the 60-epoch cap and the 2048-token check), but the
  choice of `lr=1e-4` and of the protocol was made on the overlapping split.
* **The 30-epoch cap is not binding.** With the cap raised to 60, `mlp` and
  `attention_pe` stop early at the same epochs (8 and 11) and give
  bit-identical checkpoints: training uses a constant learning rate, so the
  cap only matters for a run that would go past epoch 30.
* **The learning-rate grid is not conclusive**: on the grouped split `3e-5`
  beats `1e-4` for two heads and loses for one, and there is no point below
  `3e-5`.
* **Seeds.** Only `attention`, `cnn` and `mlp` have three seeds; every other
  head, and every other ablation, uses seed 42 only.
* **`max_length=512` truncation.** 8.4% of the original validation steps were
  not encoded, 75% of them error steps. The grouped split reuses the same
  512-token caches. On the original split, re-encoding at 2048 tokens changed
  every head's AUC by −0.002 to +0.008, none significant. On the grouped split
  it matters: the same `lr=1e-4` heads scored on a 2048-token encoding of the
  new validation set reach a higher step ROC-AUC for every head, by +0.011 to
  +0.017 (`cnn` +0.0106 … `attention` +0.0172, all p_Holm 0.0006, Holm within
  each head), while AP moves by −0.005 to +0.004 (lower at 2048 for `linear`,
  `mlp`, `cnn`, significant; n.s. for the other three). The two arms are not
  scored on the same steps: 2048 tokens keep 14,318 held-out steps against
  13,196 at 512, so part of the gain is the longer, later steps that 512 drops.
  The heads were trained on 512-token caches only.
  (`kaggle_runs/step3_local/results/eval/results_val2048/`; encoder snapshot
  `060db649` downloaded 2026-11-28, since the original encoding's snapshot was
  not in the local cache.)
* **The frozen and LoRA GSM8K caches see different steps for long candidates**
  (see the max_length note below), which affects candidates longer than 512
  tokens.
* **Single encoder, single training corpus.** Math-Shepherd's Monte-Carlo step
  labels are noisy, and nothing here separates that from the architecture
  question. Best-of-N uses one generator (Qwen2.5-0.5B-Instruct) on one benchmark.

## Repository layout

Core pipeline:

- `prepare_data.py` — builds the data files: the Math-Shepherd train/validation
  split (grouped by question by default; `overlap` measures question overlap),
  the GSM8K Best-of-N candidates, their re-grading and step-format evaluation file
- `smoke_test.py` — runs every stage below on bundled sample data in minutes
- `encoder.py` — frozen step encoder; one hidden state per `ки` marker
- `precompute_embeddings.py`, `precompute_eval_embeddings.py` — build caches;
  `--lora_path` exports from a LoRA-adapted encoder instead
- `dataset.py` — Math-Shepherd parser and loader; `collate_fn` aligns labels to
  the step markers that survive tokenization
- `reward_heads.py` — the six heads behind one interface, plus causal variants
  (`*_causal`) of the four contextual ones
- `pqm_loss.py` — PQM comparative ranking loss, plus the pointwise step-BCE
  baseline it is compared against
- `train_from_cache.py` — trains a head from cached embeddings (`--loss pqm|bce`)
- `cached_steps.py` — in-memory (or memory-mapped) store of a cache, batches
  of any size or exactly the original shards
- `train_lora.py` — the LoRA arm: adapters on the encoder plus a value head;
  resumable from its last checkpoint
- `run_experiments.py` — resumable driver for every cache-based experiment
  above, the LoRA arm, and their evaluation
- `kaggle_runs/` — the 2026-11 re-runs: step-1 re-scoring, the step-3 mapping /
  re-encoding checks, the re-shard script and the per-head training driver

Evaluation (`eval/`) and analysis (`analysis/`) are unchanged; run them as
modules from the repository root, for example `python -m eval.eval_step_metrics ...`.

Course report (`report/`): `report.pdf` is the ACL-format report written for the
course in September 2026, compiled from `main.tex` and `references.bib` with the
official ACL style files; `make_figures.py` draws `figures/` from
`results_final/` and `results_ablations/`. Its numbers come from the row-level
validation split used at the time, before the 2026-11 question-grouped re-runs
described above, so where they differ, this README is the current account. The
code version the report describes is tagged `course-submission`.

## Getting started

```bash
pip install -r requirements.txt
python -m unittest discover -v
python smoke_test.py
```

The unit tests need only `torch` and `numpy` and run on CPU in seconds.
`smoke_test.py` encodes the 150 bundled Math-Shepherd trajectories and 4 GSM8K
questions with Qwen2.5-0.5B, trains all heads, and runs every evaluation and
statistical script, Best-of-N and a small LoRA pass (about 2.5 minutes on an
RTX 4060; `--no_lora` skips the `peft` stage). Its numbers are meaningless by
design.

To reproduce the experiments:

```bash
python prepare_data.py split       # -> data/train.jsonl, data/val.jsonl, grouped by question
python prepare_data.py relabel     # -> data/gsm8k_qwen0.5b_bon16_relabeled.jsonl
python prepare_data.py convert     # relabeled candidates -> data/single_eval.jsonl
python precompute_embeddings.py --train_file data/train.jsonl --cache_dir cache/train_fixed
python precompute_embeddings.py --train_file data/val.jsonl --cache_dir cache/val_fixed
python precompute_eval_embeddings.py --eval_file data/single_eval.jsonl --cache_dir cache/single_eval
python run_experiments.py --bootstrap_samples 20000   # --dry_run lists the steps
```

## Reproduction notes

* **Environments.** Caches and the LoRA arm: torch 2.13.0+cu126,
  transformers 5.13.1, peft 0.21.0 (Python 3.13.2). Heads and evaluation:
  torch 2.5.1, CUDA 12.1. Hardware: RTX 4060 8 GB.
* **Grouped-split run without re-encoding.** `cache/train_fixed` and
  `cache/val_fixed` of the grouped split are the original caches regrouped by
  `kaggle_runs/step3_local/reshard.py` (6.7 min; 27,492 + 292 shards of 16
  trajectories, 2,519,566 + 26,533 steps). A spot check of 4,002 rows found
  every one bit-identical to its source row. Training all 10 heads took 7.2 h on
  the RTX 4060 with `--loader shards`, and the evaluation 41 min.
* **Encoding agreement check.** 1,024 random training rows re-encoded in new
  random batches of 16 with torch 2.5.1 / transformers 5.13.1: minimum step
  cosine 0.9999396, mean 0.9999958 against the cache; re-encoding 64 old shards
  in their original batch composition: minimum 0.9999624, mean 0.9999959.
  The criterion is per-trajectory minimum step cosine > 0.999 (a misaligned
  step falls far below that) and mean over all steps ≥ 0.99999. The older
  figure 0.99996 was a minimum within one environment and one batching, and
  does not apply to a check across environments with re-formed batches. The
  check was not repeated in the original torch 2.13 environment.
* **`max_length` of the GSM8K caches.** `cache/single_eval_lora_fixed`: 512
  (from the command in the original LoRA log, and the same in the grouped-split
  re-run). `cache/single_eval` (frozen
  heads): 未知 (unknown). No encoding log or metadata survives; the cache keeps
  steps beyond 512 tokens, so it was not 512. The two caches therefore see
  different numbers of steps for candidates longer than 512 tokens (173,735
  against 166,703 valid steps). To compare like with like, the candidates were
  re-encoded with the frozen encoder at 512 tokens into `cache/single_eval_512`
  (166,703 steps, the same as the LoRA cache; `kaggle_runs/step3_local/run_single512.sh`).
  On it every frozen head scores lower within question than on the old cache
  (by 0.006–0.015), and still no frozen selector beats majority voting at
  N ≥ 4; the grouped-split frozen-vs-LoRA comparisons in this README use it.
  Frozen-head numbers elsewhere in the README use the old cache.
* **Encoding through a LoRA adapter needs the torch 2.13 environment.** It failed
  with `CUBLAS_STATUS_NOT_SUPPORTED` under Python 3.11.15, torch 2.5.1, CUDA
  12.1, cuDNN 9.1.0, transformers 5.13.1, peft 0.21.0, accelerate 1.10.1, fp16,
  RTX 4060, driver 610.88 (not investigated); the grouped-split LoRA run trained
  and encoded in the torch 2.13.0+cu126 environment without the error
  (`kaggle_runs/step3_local/run_lora_clip.sh`).
* **`train_lora.py --resume` on CUDA** failed before 2026-11-30 (`RNG state must
  be a torch.ByteTensor`: the saved CPU RNG state was loaded onto the GPU); the
  earlier bit-identical resume test ran on CPU. Fixed; none of the reported runs
  was interrupted.
* Two inputs are committed because they cannot be regenerated identically: the
  GSM8K candidates were sampled without a fixed seed, and the original
  train/validation split used an unrecorded shuffle. Everything downstream is
  deterministic.
