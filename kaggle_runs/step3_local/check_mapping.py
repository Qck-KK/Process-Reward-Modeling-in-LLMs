"""Check (a) for building the question-grouped caches from the old ones.

1. Old files -> old caches: the encoder (MathShepherdStepDataset) keeps the rows that
   parse_math_shepherd accepts, in file order; kept row j sits at shard j // 16, slot
   j % 16. Every old shard is read and its labels compared with the parsed labels of
   the row that should sit there (a truncated trajectory keeps a prefix).
2. New split -> old files: every new row is matched by its (input, label) content to
   an old row (as a multiset, so duplicate rows are fine). Rows the parser rejects
   (the skipped ones) must be skipped rows in the old files too, and need no embedding.
Writes mapping.npz (per new kept row: source cache 0=train/1=val, old kept index)
and check_mapping.json. Exit code 1 on any failure.

    python kaggle_runs/step3_local/check_mapping.py --old_train ... --old_val ... \
        --old_train_cache ... --old_val_cache ... --new_train ... --new_val ... --out DIR
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset import parse_math_shepherd  # noqa: E402


def read_rows(path):
    """(key, parsed-or-None) per line, with the encoder's skipping rules."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                rows.append((("<bad json>", line), None))
                continue
            assert not ("question" in obj and "steps" in obj and "labels" in obj)
            key = (obj.get("input", ""), obj.get("label", ""))
            rows.append((key, parse_math_shepherd(*key)))
    return rows


def check_cache(rows, cache_dir, name, log):
    kept = [p for _, p in rows if p is not None]
    n_shards = len([f for f in os.listdir(cache_dir) if f.startswith("shard_")])
    stats = collections.Counter()
    j = 0
    t0 = time.time()
    for s in range(n_shards):
        shard = torch.load(os.path.join(cache_dir, "shard_{0:06d}.pt".format(s)),
                           map_location="cpu", weights_only=True)
        labels, mask = shard["labels"], shard["step_mask"].bool()
        for b in range(labels.shape[0]):
            if j >= len(kept):
                stats["extra_rows_in_cache"] += 1
                continue
            want = kept[j]["labels"]
            got = [int(x) for x in labels[b] if int(x) != -100]
            n_mask = int(mask[b].sum())
            if got == want:
                stats["labels_equal"] += 1
            elif got == want[:len(got)]:
                stats["labels_prefix_truncated"] += 1
            else:
                stats["labels_mismatch"] += 1
            if n_mask < len(got):
                stats["mask_shorter_than_labels"] += 1
            j += 1
        if s % 2000 == 0:
            log("  {0} shard {1}/{2} ({3:.0f}s)".format(name, s, n_shards, time.time() - t0))
    stats["rows_in_file"] = len(rows)
    stats["kept_rows"] = len(kept)
    stats["skipped_rows"] = len(rows) - len(kept)
    stats["rows_in_cache"] = j + stats["extra_rows_in_cache"]
    stats["shards"] = n_shards
    return dict(stats)


def main():
    a = argparse.ArgumentParser()
    for k in ("old_train", "old_val", "old_train_cache", "old_val_cache", "new_train",
              "new_val", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--skip_cache_check", action="store_true")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)

    def log(msg):
        print("[{0}] {1}".format(time.strftime("%H:%M:%S"), msg), flush=True)

    report, ok = {}, True
    old = {"train": read_rows(args.old_train), "val": read_rows(args.old_val)}
    log("old rows: train {0:,}, val {1:,}".format(len(old["train"]), len(old["val"])))

    if not args.skip_cache_check:
        for src, cache in (("train", args.old_train_cache), ("val", args.old_val_cache)):
            st = check_cache(old[src], cache, src, log)
            report["old_" + src + "_cache"] = st
            log("old {0} cache: {1}".format(src, json.dumps(st)))
            if (st.get("labels_mismatch", 0) or st.get("extra_rows_in_cache", 0)
                    or st["rows_in_cache"] != st["kept_rows"]):
                ok = False

    # content -> queue of (source, kept index); skipped content -> count
    where = collections.defaultdict(collections.deque)
    skipped_old = collections.Counter()
    for si, src in enumerate(("train", "val")):
        j = 0
        for key, parsed in old[src]:
            if parsed is None:
                skipped_old[key] += 1
            else:
                where[key].append((si, j))
                j += 1

    for name, path in (("train", args.new_train), ("val", args.new_val)):
        rows = read_rows(path)
        mapping, miss, skip_ok, skip_bad = [], 0, 0, 0
        for key, parsed in rows:
            if parsed is None:
                if skipped_old[key] > 0:
                    skipped_old[key] -= 1
                    skip_ok += 1
                else:
                    skip_bad += 1
                continue
            if where[key]:
                mapping.append(where[key].popleft())
            else:
                miss += 1
        mapping = np.array(mapping, dtype=np.int64).reshape(-1, 2)
        np.save(os.path.join(args.out, "mapping_{0}.npy".format(name)), mapping)
        st = {"rows": len(rows), "kept_rows": int(len(mapping)) + miss, "mapped": int(len(mapping)),
              "unmapped_kept_rows": miss, "skipped_rows_matched_to_old_skipped": skip_ok,
              "skipped_rows_not_in_old_skipped": skip_bad,
              "from_old_train": int((mapping[:, 0] == 0).sum()),
              "from_old_val": int((mapping[:, 0] == 1).sum())}
        report["new_" + name] = st
        log("new {0}: {1}".format(name, json.dumps(st)))
        if miss or skip_bad:
            ok = False
    left = sum(len(q) for q in where.values())
    report["old_kept_rows_not_used"] = left
    report["old_skipped_rows_not_used"] = sum(skipped_old.values())
    if left or report["old_skipped_rows_not_used"]:
        ok = False
    report["pass"] = ok
    json.dump(report, open(os.path.join(args.out, "check_mapping.json"), "w"), indent=2)
    log("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
