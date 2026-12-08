"""Build the training and evaluation files of the teacher-label experiment.

From the labelled sample (label_steps.py output) it writes, in the parsed
question/steps/labels format that precompute_embeddings.py reads:

    <out>/<variant>_train.jsonl, <out>/<variant>_val.jsonl   for each variant
    <out>/processbench_gsm8k.jsonl                            evaluation set
    <out>/sets_summary.json                                   sizes and label rates

Variants (same solutions, different step labels):
    mc            Math-Shepherd Monte Carlo labels
    teacher       first error named by the teacher
    teacher_calc  earliest of the teacher's first error and the first wrong
                  calculator annotation (calc_check.py)
    agree         only the solutions where teacher and MC name the same first
                  error, with those labels

The train/val split (90/10 by question) is the same for every variant, so the
variants differ only in labels (and, for `agree`, in which solutions remain).
ProcessBench GSM8K is converted with labels from its human first-error index
(steps before it "+", from it on "-"); it needs the `datasets` package.

    python experiments/teacher_labels/make_sets.py `
        --labels data/teacher_labels/train_teacher.jsonl --out data/teacher_labels/sets
"""

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from calc_check import calc_first_error  # noqa: E402
from teacher import labels_from_first_error  # noqa: E402

VARIANTS = ["mc", "teacher", "teacher_calc", "agree"]


def in_val(question, fraction, seed):
    key = "{0}:{1}".format(seed, " ".join(question.lower().split()))
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:15], 16) / 16.0 ** 15 < fraction


def variant_labels(row, variant):
    n = len(row["steps"])
    if variant == "mc":
        return row["mc_labels"]
    teacher = row["teacher_first_error"]
    if teacher is None:
        return None
    if variant == "teacher":
        return labels_from_first_error(teacher, n)
    if variant == "teacher_calc":
        hits = [i for i in (teacher, calc_first_error(row["steps"])) if i != -1]
        return labels_from_first_error(min(hits) if hits else -1, n)
    if variant == "agree":
        return row["mc_labels"] if teacher == row["mc_first_error"] else None
    raise ValueError(variant)


def processbench_rows(split):
    from datasets import load_dataset
    rows = []
    for r in load_dataset("Qwen/ProcessBench", split=split):
        steps = ["Step {0}: {1}".format(i + 1, s.replace("ки", "").strip())
                 for i, s in enumerate(r["steps"])]
        rows.append({"id": str(r["id"]), "question": r["problem"], "steps": steps,
                     "labels": labels_from_first_error(r["label"], len(steps))})
    return rows


def write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def rate(rows):
    labels = [x for r in rows for x in r["labels"]]
    return {"solutions": len(rows), "steps": len(labels),
            "positive_step_rate": round(sum(labels) / len(labels), 4) if labels else None,
            "solutions_with_error": sum(0 in r["labels"] for r in rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--processbench_split", default="gsm8k")
    p.add_argument("--skip_processbench", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    with open(args.labels, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    summary = {"source": args.labels, "labelled": len(rows)}
    for variant in VARIANTS:
        parts = {"train": [], "val": []}
        for r in rows:
            labels = variant_labels(r, variant)
            if labels is None:
                continue
            part = "val" if in_val(r["question"], args.val_fraction, args.seed) else "train"
            parts[part].append({"id": r["id"], "question": r["question"],
                                "steps": r["steps"], "labels": labels})
        for part, items in parts.items():
            write(os.path.join(args.out, "{0}_{1}.jsonl".format(variant, part)), items)
            summary["{0}_{1}".format(variant, part)] = rate(items)
        print("[sets] {0}: train {1}, val {2}".format(variant, len(parts["train"]), len(parts["val"])))
    if not args.skip_processbench:
        pb = processbench_rows(args.processbench_split)
        write(os.path.join(args.out, "processbench_{0}.jsonl".format(args.processbench_split)), pb)
        summary["processbench_" + args.processbench_split] = rate(pb)
        print("[sets] processbench {0}: {1}".format(args.processbench_split, len(pb)))
    with open(os.path.join(args.out, "sets_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
