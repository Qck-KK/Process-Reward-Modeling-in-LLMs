"""The step-1 cache-consistency check, run locally: re-encode the first 1,024 GSM8K
candidates (64 questions, the same shard boundaries as the caches) with the frozen
encoder and with the LoRA adapter, and compare per-step cosine with the BoN caches.

    python kaggle_runs/step3_local/check_bon_cache.py --inputs F:/PRM-kaggle-upload/prm-rerun-inputs --out DIR
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--inputs", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=1024)
    a.add_argument("--threshold", type=float, default=0.99996)
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    subset = os.path.join(args.out, "single_eval_first{0}.jsonl".format(args.n))
    with open(os.path.join(args.inputs, "data", "single_eval.jsonl"), encoding="utf-8") as f, \
            open(subset, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= args.n:
                break
            g.write(line)
    res = {}
    for tag, old, extra in [
            ("frozen", "cache/single_eval", []),
            ("lora", "cache/single_eval_lora_fixed",
             ["--lora_path", os.path.join(args.inputs, "checkpoints", "lora", "adapter")])]:
        new = os.path.join(args.out, "bon_" + tag)
        with open(os.path.join(args.out, "bon_{0}.log".format(tag)), "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, "precompute_eval_embeddings.py", "--eval_file",
                                   subset, "--cache_dir", new, "--batch_size", "16",
                                   "--max_length", "512", "--dtype", "float16", *extra],
                                  cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            res[tag] = {"error": "encoding exit {0}, see bon_{1}.log".format(code, tag)}
            continue
        cos, masks_equal, paths = [], True, sorted(glob.glob(os.path.join(new, "shard_*.pt")))
        for p in paths:
            x = torch.load(p, map_location="cpu", weights_only=True)
            y = torch.load(os.path.join(args.inputs, old, os.path.basename(p)), map_location="cpu",
                           weights_only=True)
            mx, my = x["step_mask"].bool(), y["step_mask"].bool()
            if mx.shape != my.shape or not torch.equal(mx, my):
                masks_equal = False
                continue
            cos.append(torch.nn.functional.cosine_similarity(
                x["step_hidden"].float()[mx], y["step_hidden"].float()[my], dim=-1))
        c = torch.cat(cos)
        res[tag] = {"shards": len(paths), "step_masks_equal": masks_equal, "n_steps": int(c.numel()),
                    "cos_min": float(c.min()), "cos_mean": float(c.mean()),
                    "cos_q0.001": float(torch.quantile(c, 0.001)),
                    "steps_below_threshold": int((c < args.threshold).sum()),
                    "pass": masks_equal and float(c.min()) >= args.threshold}
    res["threshold"] = args.threshold
    print(json.dumps(res, indent=2))
    json.dump(res, open(os.path.join(args.out, "check_bon_cache.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
