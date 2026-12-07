"""Check the teacher against human first-error labels on ProcessBench.

ProcessBench (Qwen/ProcessBench, arXiv:2412.06559) gives each solution the index
of its first wrong step, or -1. The score is the harmonic mean (F1) of accuracy
on erroneous solutions (exact first-error index) and on correct ones (-1),
the metric of the ProcessBench paper. Results go to --out one line per solution
and the job resumes like label_steps.py.

Example (PowerShell, teacher on port 8080; needs the `datasets` package once to
download the split, or pass --file with a local JSONL copy):

    python experiments/teacher_labels/validate_processbench.py --split gsm8k `
        --out data/teacher_labels/processbench_gsm8k.jsonl
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from teacher import TeacherClient  # noqa: E402
from label_steps import done_ids  # noqa: E402


def load_rows(split, file):
    if file:
        with open(file, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset
    return [dict(r) for r in load_dataset("Qwen/ProcessBench", split=split)]


def scores(rows):
    err = [r for r in rows if r["label"] != -1]
    ok = [r for r in rows if r["label"] == -1]
    acc_err = sum(r["pred"] == r["label"] for r in err) / len(err) if err else 0.0
    acc_ok = sum(r["pred"] == -1 for r in ok) / len(ok) if ok else 0.0
    f1 = 2 * acc_err * acc_ok / (acc_err + acc_ok) if acc_err + acc_ok else 0.0
    unparsed = sum(r["pred"] is None for r in rows)
    return {"n": len(rows), "n_error": len(err), "n_correct": len(ok),
            "acc_error": round(acc_err, 4), "acc_correct": round(acc_ok, 4),
            "f1": round(f1, 4), "unparsed": unparsed}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split", default="gsm8k", choices=["gsm8k", "math", "olympiadbench", "omnimath"])
    p.add_argument("--file", default=None, help="local JSONL with problem/steps/label instead of HF")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--base_url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default=None)
    p.add_argument("--votes", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--no_think", action="store_true")
    p.add_argument("--score_only", action="store_true", help="print the scores of --out and exit")
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if not args.score_only:
        client = TeacherClient(args.base_url, args.model, timeout=args.timeout,
                               max_tokens=args.max_tokens, no_think=args.no_think)
        rows = load_rows(args.split, args.file)
        finished = done_ids(args.out)
        todo = [r for r in rows if str(r["id"]) not in finished]
        if args.limit:
            todo = todo[:args.limit]
        print("teacher {0}; {1} done, {2} to do".format(client.model, len(finished), len(todo)), flush=True)
        start = time.time()
        for i, row in enumerate(todo, 1):
            try:
                result = client.judge(row["problem"], row["steps"], votes=args.votes,
                                      temperature=args.temperature)
            except RuntimeError as error:
                print("stop: {0}".format(error), flush=True)
                break
            out = {"id": str(row["id"]), "label": row["label"], "pred": result["first_error"],
                   "agree": result["agree"], "votes": result["votes"], "teacher": client.model,
                   "usage": result["usage"], "replies": result["replies"]}
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            elapsed = time.time() - start
            print("{0}/{1} label={2} pred={3} avg {4:.0f}s eta {5:.1f}h".format(
                i, len(todo), row["label"], result["first_error"], elapsed / i,
                elapsed / i * (len(todo) - i) / 3600), flush=True)

    with open(args.out, "r", encoding="utf-8") as f:
        done = [json.loads(line) for line in f if line.strip()]
    result = scores(done)
    print(json.dumps(result))
    with open(os.path.splitext(args.out)[0] + "_scores.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
