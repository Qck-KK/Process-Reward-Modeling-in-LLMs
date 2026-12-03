"""Spot-check the re-sharded caches: for random new rows, the step_hidden / step_mask /
labels must equal the mapped old cache row exactly (bit for bit, fp16).

    python kaggle_runs/step3_local/verify_reshard.py --mapping_dir ... --old_train_cache ... \
        --old_val_cache ... --new_train ... --new_val ... --n 2000
"""
import argparse
import json
import os

import numpy as np
import torch


def main():
    a = argparse.ArgumentParser()
    for k in ("mapping_dir", "old_train_cache", "old_val_cache", "new_train", "new_val"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--n", type=int, default=2000)
    args = a.parse_args()
    old = {0: args.old_train_cache, 1: args.old_val_cache}
    load = lambda d, s: torch.load(os.path.join(d, "shard_{0:06d}.pt".format(s)),
                                   map_location="cpu", weights_only=True)
    res = {}
    for name, new in (("train", args.new_train), ("val", args.new_val)):
        mapping = np.load(os.path.join(args.mapping_dir, "mapping_{0}.npy".format(name)))
        n_shards = len([f for f in os.listdir(new) if f.startswith("shard_")])
        rng = np.random.default_rng(0)
        rows = rng.choice(len(mapping), size=min(args.n, len(mapping)), replace=False)
        rows = np.unique(np.concatenate([rows, [0, len(mapping) - 1]]))
        bad = 0
        for i in rows:
            ns = load(new, i // 16)
            src, j = (int(x) for x in mapping[i])
            os_ = load(old[src], j // 16)
            nm, om = ns["step_mask"][i % 16].bool(), os_["step_mask"][j % 16].bool()
            nl = [x for x in ns["labels"][i % 16].tolist() if x != -100]
            ol = [x for x in os_["labels"][j % 16].tolist() if x != -100]
            same = (int(nm.sum()) == int(om.sum()) and nl == ol and torch.equal(
                ns["step_hidden"][i % 16][nm], os_["step_hidden"][j % 16][om]))
            bad += not same
        res[name] = {"shards": n_shards, "expected_shards": (len(mapping) + 15) // 16,
                     "rows_checked": int(len(rows)), "rows_not_identical": bad}
    res["pass"] = all(r["rows_not_identical"] == 0 and r["shards"] == r["expected_shards"]
                      for r in res.values())
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
