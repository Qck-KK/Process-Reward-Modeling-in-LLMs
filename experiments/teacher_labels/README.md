# Teacher-label distillation

Question: are step labels from a judge LLM better training targets for the
frozen-encoder reward heads than Math-Shepherd's Monte Carlo labels?

The teacher is a local model behind an OpenAI-compatible endpoint (here
Qwen4-35B-A3B served by Strata on `http://127.0.0.1:8080/v1`). For each
solution it names the first wrong step, or -1; steps before that step are
labelled "+", that step and every later one "-". This is the ProcessBench
protocol, so the same judge can be scored against human labels.

## Results so far (2026-12-08)

Teacher: `qwen4-35b-a3b-compact`, one greedy reply per solution, thinking on,
about 7 s per solution on an RTX 4060.

**ProcessBench GSM8K** (400 solutions, human labels): accuracy 0.787 on the
207 erroneous solutions, 0.990 on the 193 correct ones, **F1 0.877**. For
scale, the ProcessBench paper reports GSM8K F1 88.0 for QwQ-32B-Preview and
76.2 for Qwen2.5-72B-Instruct (both majority vote over 8 samples), and 47.9
for Math-Shepherd-PRM-7B, a PRM trained on Monte Carlo labels.

**Math-Shepherd sample** (2000 GSM8K-task solutions from the grouped training
split, 1000 with an MC error): all replies parsed. Teacher and MC name the
same first error in 1604 (80.2%); 88.6% of steps get the same label.

| disagreement | solutions |
|---|---:|
| both find an error, teacher's is earlier | 145 |
| both find an error, teacher's is later | 110 |
| MC: no error, teacher: error | 109 |
| MC: error, teacher: no error | 32 |

Reading samples of both one-sided groups: where MC sees no error the teacher
often points at a wrong step that happened to reach the right answer (an MC
false positive); where the teacher sees no error it often missed an
arithmetic slip that the calculator annotation shows (e.g. `<<65*45=2975>>`).
Checking the annotations (`calc_check.py`) finds a wrong result in 449
solutions; the teacher misses 70 of them, MC misses 80. This motivates the
`teacher_calc` variant.

`labels/` holds the first-error indices per solution (no solution text) and
the ProcessBench predictions and scores.

## Steps

1. **Validate the teacher** on ProcessBench GSM8K (400 solutions with human
   first-error labels). Report accuracy on erroneous and on correct solutions
   and their harmonic mean (F1), as in the ProcessBench paper.
2. **Label a Math-Shepherd sample**: a seeded sample of GSM8K-task solutions
   from the training split, half with at least one "-" Monte Carlo label. The
   validation split and the GSM8K test questions used for Best-of-N are never
   labelled.
3. **Train the heads on the same sample four ways** (`make_sets.py`): Monte
   Carlo labels, teacher labels, teacher plus calculator check, and only the
   solutions where teacher and MC agree. The sample is much
   smaller than the full split, so the comparison is between label sources at a
   fixed size, not against the full-data heads.
4. **Evaluate** (`run_experiment.py`): step ROC-AUC on ProcessBench GSM8K
   with its human labels (primary, since neither label source made them) and
   on the grouped Math-Shepherd validation split (secondary; its MC labels
   favour the `mc` variant). Heads linear, mlp and attention, seeds 42–44.

## Commands

From the repository root, with the teacher running:

```powershell
# 1. ProcessBench (needs `datasets` once to download the split)
python experiments/teacher_labels/validate_processbench.py --split gsm8k `
    --out data/teacher_labels/processbench_gsm8k.jsonl

# 2. Try 20 solutions, check the speed in the log, then drop --limit
python experiments/teacher_labels/label_steps.py `
    --input F:/PRM-kaggle-data/step3/data/train.jsonl `
    --out data/teacher_labels/train_teacher.jsonl --n 2000 --limit 20
```

Both scripts append one JSON line per solution and skip finished ones when
re-run, so they can be stopped (Ctrl+C) and resumed. `label_steps.py` also
writes a `.log` file next to its output with the time per solution and the
running agreement with the Monte Carlo labels.

Useful options: `--votes 3` (majority of three replies, the first greedy),
`--no_think` (asks the server to turn thinking off, much faster but usually
less accurate), `--max_tokens` (default 4096), `--model` (default: the first
model the server lists).

Then, with the teacher server stopped (the encoder needs the GPU):

```powershell
python experiments/teacher_labels/make_sets.py `
    --labels data/teacher_labels/train_teacher.jsonl --out data/teacher_labels/sets
python experiments/teacher_labels/run_experiment.py --sets data/teacher_labels/sets `
    --val_cache F:/PRM-kaggle-data/step3/repo/cache/val_fixed
```

`run_experiment.py` skips finished encodings, checkpoints and evaluations, and
writes `results/runs.csv` and `results/summary.md`. Outputs under `data/` and
`checkpoints/` are ignored by git.
