"""Encode, train and evaluate the teacher-label variants; resumable.

For every variant from make_sets.py it encodes the train and val files with the
frozen encoder, trains each head with each seed (train_from_cache.py, the
reported protocol: lr 1e-4, up to 30 epochs, early stopping on the variant's own
val labels), and scores the head with eval.eval_step_metrics on

    processbench   ProcessBench GSM8K, human first-error labels (primary: the
                   labels come from neither label source being compared)
    mc_val         optional, the question-grouped Math-Shepherd validation cache
                   (--val_cache); its labels are Monte Carlo labels, so it
                   favours the mc variant and is reported as secondary

Results: <out>/runs.csv (one row per variant/head/seed) and <out>/summary.md.
Finished steps are skipped on a re-run. Run from the repository root with the
GPU free (stop the teacher server first):

    python experiments/teacher_labels/run_experiment.py --sets data/teacher_labels/sets `
        --val_cache F:/PRM-kaggle-data/step3/repo/cache/val_fixed
"""

import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
METRICS = ["step_roc_auc", "step_average_precision", "step_balanced_accuracy"]


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def run(cmd, logfile):
    os.makedirs(os.path.dirname(logfile), exist_ok=True)
    log(" ".join(cmd))
    with open(logfile, "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
    if code != 0:
        log("FAILED (exit {0}), see {1}".format(code, logfile))
        sys.exit(code)


def encoded(cache):
    return (os.path.exists(os.path.join(cache, "hidden_size.txt"))
            and glob.glob(os.path.join(cache, "shard_*.pt")))


def encode(jsonl, cache, args):
    if encoded(cache):
        return
    run([sys.executable, "precompute_embeddings.py", "--train_file", jsonl, "--cache_dir", cache,
         "--model_name", args.model_name, "--max_length", str(args.max_length),
         "--batch_size", "16", "--dtype", "float16"],
        os.path.join(args.out, "logs", "encode_" + os.path.basename(cache) + ".log"))


def evaluate(cache, head, ckpt, results_dir, args, name):
    path = os.path.join(results_dir, head + "_step_metrics.json")
    if not os.path.exists(path):
        run([sys.executable, "-m", "eval.eval_step_metrics", "--cache_dir", cache, "--head", head,
             "--checkpoint", ckpt, "--calibration_fraction", "0.5", "--split_seed", "42",
             "--results_dir", results_dir],
            os.path.join(args.out, "logs", "eval_{0}.log".format(name)))
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def mean_sd(values):
    if not values:
        return "–"
    if len(values) == 1:
        return "{0:.4f}".format(values[0])
    return "{0:.4f} ± {1:.4f}".format(statistics.mean(values), statistics.stdev(values))


def summarize(rows, args):
    evals = ["processbench"] + (["mc_val"] if args.val_cache else [])
    lines = ["# Teacher-label experiment", "",
             "Step ROC-AUC on the held-out half of each evaluation set, mean ± sd over seeds "
             "{0}. Primary: ProcessBench GSM8K (human labels). Secondary: grouped Math-Shepherd "
             "validation (Monte Carlo labels, favours `mc`).".format(", ".join(map(str, args.seeds))), ""]
    for ev in evals:
        lines += ["## {0}".format(ev), "",
                  "| variant | " + " | ".join(args.heads) + " | all heads |",
                  "|---|" + "---|" * (len(args.heads) + 1)]
        for v in args.variants:
            cells = []
            for h in args.heads + [None]:
                vals = [r["{0}_step_roc_auc".format(ev)] for r in rows
                        if r["variant"] == v and (h is None or r["head"] == h)]
                cells.append(mean_sd(vals))
            lines.append("| {0} | {1} |".format(v, " | ".join(cells)))
        lines.append("")
        lines += ["Paired difference to `mc` (same head and seed), {0}:".format(ev), ""]
        for v in args.variants:
            if v == "mc":
                continue
            diffs = []
            for r in rows:
                if r["variant"] != v:
                    continue
                base = [b for b in rows if b["variant"] == "mc" and b["head"] == r["head"]
                        and b["seed"] == r["seed"]]
                if base:
                    diffs.append(r["{0}_step_roc_auc".format(ev)] - base[0]["{0}_step_roc_auc".format(ev)])
            if diffs:
                lines.append("- {0} − mc: {1} (n = {2}, positive in {3})".format(
                    v, mean_sd(diffs), len(diffs), sum(d > 0 for d in diffs)))
        lines.append("")
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sets", required=True, help="output directory of make_sets.py")
    p.add_argument("--cache_root", default="data/teacher_labels/cache")
    p.add_argument("--out", default="experiments/teacher_labels/results")
    p.add_argument("--val_cache", default=None, help="question-grouped Math-Shepherd val cache")
    p.add_argument("--variants", nargs="+", default=["mc", "teacher", "teacher_calc", "agree"])
    p.add_argument("--heads", nargs="+", default=["linear", "mlp", "attention"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--max_length", type=int, default=512)
    args = p.parse_args()
    os.chdir(ROOT)

    pb_cache = os.path.join(args.cache_root, "processbench_gsm8k")
    encode(os.path.join(args.sets, "processbench_gsm8k.jsonl"), pb_cache, args)
    rows = []
    for variant in args.variants:
        caches = {}
        for part in ("train", "val"):
            caches[part] = os.path.join(args.cache_root, "{0}_{1}".format(variant, part))
            encode(os.path.join(args.sets, "{0}_{1}.jsonl".format(variant, part)), caches[part], args)
        for head in args.heads:
            for seed in args.seeds:
                tag = "{0}__{1}__s{2}".format(variant, head, seed)
                run_dir = os.path.join(args.out, "runs", tag)
                ckpt = os.path.join("checkpoints", "teacher_labels", tag + "_head.pt")
                if not os.path.exists(ckpt):
                    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
                    run([sys.executable, "train_from_cache.py", "--cache_dir", caches["train"],
                         "--val_cache_dir", caches["val"], "--head", head, "--seed", str(seed),
                         "--save_path", ckpt, "--results_dir", run_dir],
                        os.path.join(args.out, "logs", "train_{0}.log".format(tag)))
                row = {"variant": variant, "head": head, "seed": seed}
                m = evaluate(pb_cache, head, ckpt, os.path.join(run_dir, "processbench"), args,
                             tag + "__processbench")
                row.update({"processbench_" + k: m[k] for k in METRICS})
                if args.val_cache:
                    m = evaluate(args.val_cache, head, ckpt, os.path.join(run_dir, "mc_val"), args,
                                 tag + "__mc_val")
                    row.update({"mc_val_" + k: m[k] for k in METRICS})
                rows.append(row)
                log("{0}: processbench AUC {1:.4f}".format(tag, row["processbench_step_roc_auc"]))
    with open(os.path.join(args.out, "runs.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows, args)


if __name__ == "__main__":
    main()
