"""Label Math-Shepherd solutions step by step with a local teacher model.

Samples a fixed, seeded subset of a Math-Shepherd file (raw input/label rows or
parsed question/steps/labels rows), half with at least one "-" Monte Carlo label
and half without, asks the teacher for the first wrong step, and appends one
JSON line per solution to --out. Re-running with the same arguments skips the
solutions already in --out, so the job can be stopped and resumed at any time.

Example (PowerShell, from the repository root, teacher served on port 8080):

    python experiments/teacher_labels/label_steps.py --input data/train.jsonl `
        --out data/teacher_labels/train_teacher.jsonl --n 2000 --limit 20
"""

import argparse
import hashlib
import heapq
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from teacher import TeacherClient, first_error_from_labels, labels_from_first_error  # noqa: E402


def parse_math_shepherd(input_text, label_text):
    from dataset import parse_math_shepherd as parse  # repository parser (imports torch)
    return parse(input_text, label_text)


def record_of(row):
    if "steps" in row and "labels" in row and "question" in row:
        rec = {"question": row["question"], "steps": row["steps"], "labels": row["labels"]}
    else:
        rec = parse_math_shepherd(row.get("input", ""), row.get("label", ""))
        if rec is None:
            return None
    rec["task"] = row.get("task", "")
    return rec


def record_id(rec):
    text = rec["question"] + "\x1f" + "\x1e".join(rec["steps"])
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def sample(path, n, seed, task, max_steps):
    """Seeded uniform sample of n records, balanced between MC-correct and MC-wrong.

    Each record gets a key from a hash of (seed, id); the n/2 smallest keys of each
    bucket are kept, which is a uniform sample that does not depend on file order.
    """
    per_bucket = {True: n - n // 2, False: n // 2}  # True = has an error
    heaps = {True: [], False: []}
    seen = skipped = 0
    ids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if task and row.get("task", "").lower() != task.lower():
                continue
            rec = record_of(row)
            if rec is None or not rec["steps"] or len(rec["steps"]) > max_steps:
                skipped += 1
                continue
            seen += 1
            rid = record_id(rec)
            if rid in ids:  # identical solutions appear more than once
                continue
            ids.add(rid)
            key = int(hashlib.sha256("{0}:{1}".format(seed, rid).encode()).hexdigest()[:15], 16)
            bucket = 0 in rec["labels"]
            heap = heaps[bucket]
            item = (-key, rid, rec)
            if len(heap) < per_bucket[bucket]:
                heapq.heappush(heap, item)
            elif -heap[0][0] > key:
                heapq.heapreplace(heap, item)
    chosen = [(-k, rid, rec) for bucket in heaps.values() for (k, rid, rec) in bucket]
    random.Random(seed).shuffle(chosen)  # mix buckets so a partial run stays balanced
    print("[sample] {0:,} usable records, {1:,} skipped; kept {2:,} ({3} with an MC error)".format(
        seen, skipped, len(chosen), len(heaps[True])), flush=True)
    return [(rid, rec) for _, rid, rec in chosen]


def done_ids(path):
    ids = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Math-Shepherd JSONL, e.g. data/train.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2000, help="solutions in the sample")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new labels (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", default="GSM8K", help="keep rows whose 'task' field matches; '' = all")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--base_url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default=None, help="default: first model listed by the server")
    p.add_argument("--votes", type=int, default=1, help="replies per solution (first greedy)")
    p.add_argument("--temperature", type=float, default=0.6, help="for votes after the first")
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--no_think", action="store_true",
                   help="ask the server to disable thinking (chat_template_kwargs)")
    args = p.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    log_path = os.path.splitext(args.out)[0] + ".log"

    def log(msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    client = TeacherClient(args.base_url, args.model, timeout=args.timeout,
                           max_tokens=args.max_tokens, no_think=args.no_think)
    log("teacher {0} at {1}; votes={2}, no_think={3}".format(
        client.model, client.base_url, args.votes, args.no_think))

    todo = sample(args.input, args.n, args.seed, args.task, args.max_steps)
    finished = done_ids(args.out)
    todo = [(rid, rec) for rid, rec in todo if rid not in finished]
    if args.limit:
        todo = todo[:args.limit]
    log("{0} already labelled, {1} to do".format(len(finished), len(todo)))

    start, parsed_ok, same_as_mc = time.time(), 0, 0
    for i, (rid, rec) in enumerate(todo, 1):
        t0 = time.time()
        try:
            result = client.judge(rec["question"], rec["steps"], votes=args.votes,
                                  temperature=args.temperature)
        except RuntimeError as error:
            log("stop: {0}".format(error))
            break
        seconds = time.time() - t0
        fe = result["first_error"]
        mc_fe = first_error_from_labels(rec["labels"])
        out = {
            "id": rid, "task": rec["task"], "question": rec["question"], "steps": rec["steps"],
            "mc_labels": rec["labels"], "mc_first_error": mc_fe,
            "teacher_first_error": fe,
            "teacher_labels": None if fe is None else labels_from_first_error(fe, len(rec["steps"])),
            "agree": result["agree"], "votes": result["votes"],
            "teacher": client.model, "seconds": round(seconds, 1),
            "usage": result["usage"], "replies": result["replies"],
        }
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        parsed_ok += fe is not None
        same_as_mc += fe == mc_fe
        elapsed = time.time() - start
        eta = elapsed / i * (len(todo) - i)
        log("{0}/{1} {2:.0f}s first_error teacher={3} mc={4} | parsed {5}/{0}, "
            "same as MC {6}/{0}, avg {7:.0f}s, eta {8:.1f}h".format(
                i, len(todo), seconds, fe, mc_fe, parsed_ok, same_as_mc,
                elapsed / i, eta / 3600))
    log("done")


if __name__ == "__main__":
    main()
