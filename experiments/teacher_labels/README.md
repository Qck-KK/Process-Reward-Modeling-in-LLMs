# Teacher-label distillation

Question: are step labels from a judge LLM better training targets for the
frozen-encoder reward heads than Math-Shepherd's Monte Carlo labels?

The teacher is a local model behind an OpenAI-compatible endpoint (here
Qwen4-35B-A3B served by Strata on `http://127.0.0.1:8080/v1`). For each
solution it names the first wrong step, or -1; steps before that step are
labelled "+", that step and every later one "-". This is the ProcessBench
protocol, so the same judge can be scored against human labels.

## Steps

1. **Validate the teacher** on ProcessBench GSM8K (400 solutions with human
   first-error labels). Report accuracy on erroneous and on correct solutions
   and their harmonic mean (F1), as in the ProcessBench paper.
2. **Label a Math-Shepherd sample**: a seeded sample of GSM8K-task solutions
   from the training split, half with at least one "-" Monte Carlo label. The
   validation split and the GSM8K test questions used for Best-of-N are never
   labelled.
3. **Train the heads on the same sample three ways**: Monte Carlo labels,
   teacher labels, and only the solutions where both agree. The sample is much
   smaller than the full split, so the comparison is between label sources at a
   fixed size, not against the full-data heads.
4. **Evaluate** with the existing protocols (step metrics on the grouped
   validation split, GSM8K Best-of-N), with bootstrap intervals and Holm
   correction.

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

Outputs under `data/` are ignored by git; copy the final label files and
scores here when the run is done.
