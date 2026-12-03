"""Diagnostic for check (b): re-encode some old training shards with exactly their
original batch composition (same 16 trajectories, same padding) and compare with
the cache. Separates the environment's numerical noise from any effect of
re-grouping trajectories into new batches.

    python kaggle_runs/step3_local/check_samebatch.py --old_train ... --old_train_cache ... --out DIR
"""
import argparse
import functools
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset import MathShepherdStepDataset, collate_fn  # noqa: E402
from encoder import FrozenStepEncoder  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    for k in ("old_train", "old_train_cache", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--n_shards", type=int, default=64)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--threshold", type=float, default=0.99996)
    args = a.parse_args()
    ds = MathShepherdStepDataset(args.old_train, max_length=512)
    n_shards = (len(ds) + 15) // 16
    shards = np.sort(np.random.default_rng(args.seed).choice(n_shards, args.n_shards, replace=False))
    enc = FrozenStepEncoder(dtype=torch.float16).to("cuda").eval()
    collate = functools.partial(collate_fn, tokenizer=enc.tokenizer, max_length=512)
    cos, masks_equal = [], 0
    for s in shards:
        batch = collate([ds[i] for i in range(16 * s, min(16 * s + 16, len(ds)))])
        with torch.no_grad():
            h, m = enc(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
        old = torch.load(os.path.join(args.old_train_cache, "shard_{0:06d}.pt".format(s)),
                         map_location="cpu", weights_only=True)
        om, m = old["step_mask"].bool(), m.cpu()
        if om.shape != m.shape or not torch.equal(om, m):
            continue
        masks_equal += 1
        cos.append(torch.nn.functional.cosine_similarity(
            h.float().cpu()[m], old["step_hidden"].float()[om], dim=-1))
    c = torch.cat(cos)
    res = {"shards": int(len(shards)), "shards_with_equal_masks": masks_equal,
           "n_steps": int(c.numel()), "cos_min": float(c.min()), "cos_mean": float(c.mean()),
           "cos_q0.001": float(torch.quantile(c, 0.001)), "cos_median": float(c.median()),
           "steps_below_threshold": int((c < args.threshold).sum()), "threshold": args.threshold,
           "torch": torch.__version__}
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(args.out, "check_samebatch.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
