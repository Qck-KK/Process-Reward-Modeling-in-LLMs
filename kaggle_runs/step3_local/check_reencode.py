"""Check (b): re-encode a random sample of training trajectories and compare with the
old cache rows that the grouped caches will be built from (per-step cosine).

Uses the same encoder code and settings as precompute_embeddings.py (Qwen2.5-0.5B,
fp16, batch 16, max_length 512); batches here are random samples, so a trajectory's
padding differs from the original batch. Writes check_reencode.json.

    python kaggle_runs/step3_local/check_reencode.py --new_train ... --mapping DIR/mapping_train.npy \
        --old_train_cache ... --old_val_cache ... --out DIR --n 1024 --seed 42
"""
import argparse
import functools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dataset import MathShepherdStepDataset, collate_fn  # noqa: E402
from encoder import FrozenStepEncoder  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    for k in ("new_train", "mapping", "old_train_cache", "old_val_cache", "out"):
        a.add_argument("--" + k, required=True)
    a.add_argument("--n", type=int, default=1024)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--threshold", type=float, default=0.99996)
    args = a.parse_args()

    ds = MathShepherdStepDataset(args.new_train, max_length=512)
    mapping = np.load(args.mapping)
    assert len(ds) == len(mapping), (len(ds), len(mapping))
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(ds), size=args.n, replace=False))

    enc = FrozenStepEncoder(dtype=torch.float16).to("cuda").eval()
    collate = functools.partial(collate_fn, tokenizer=enc.tokenizer, max_length=512)
    caches = {0: args.old_train_cache, 1: args.old_val_cache}
    cos_all, row_min, mask_equal, n_rows = [], [], 0, 0
    t0 = time.time()
    for start in range(0, len(pick), 16):
        idx = pick[start:start + 16]
        batch = collate([ds[int(i)] for i in idx])
        with torch.no_grad():
            h, m = enc(batch["input_ids"].cuda(), batch["attention_mask"].cuda())
        h, m = h.float().cpu(), m.cpu()
        for b, i in enumerate(idx):
            src, j = (int(x) for x in mapping[i])
            old = torch.load(os.path.join(caches[src], "shard_{0:06d}.pt".format(j // 16)),
                             map_location="cpu", weights_only=True)
            om = old["step_mask"][j % 16].bool()
            oh = old["step_hidden"][j % 16].float()[om]
            nh = h[b][m[b]]
            n_rows += 1
            if nh.shape[0] != oh.shape[0]:
                continue
            mask_equal += 1
            if nh.shape[0] == 0:  # every step truncated away at 512 tokens, in both
                continue
            c = torch.nn.functional.cosine_similarity(nh, oh, dim=-1)
            cos_all.append(c)
            row_min.append(float(c.min()))
    c = torch.cat(cos_all)
    q = torch.quantile(c, torch.tensor([0.0001, 0.001, 0.01, 0.5]))
    res = {"n_rows": n_rows, "rows_with_equal_step_count": mask_equal, "n_steps": int(c.numel()),
           "cos_min": float(c.min()), "cos_mean": float(c.mean()),
           "cos_q0.0001": float(q[0]), "cos_q0.001": float(q[1]), "cos_q0.01": float(q[2]),
           "cos_median": float(q[3]),
           "steps_below_threshold": int((c < args.threshold).sum()),
           "rows_with_a_step_below_threshold": int(sum(r < args.threshold for r in row_min)),
           "threshold": args.threshold, "seed": args.seed,
           "torch": torch.__version__, "minutes": (time.time() - t0) / 60}
    import transformers
    res["transformers"] = transformers.__version__
    res["pass"] = (mask_equal == n_rows and res["cos_min"] >= args.threshold)
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(args.out, "check_reencode.json"), "w"), indent=2)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
