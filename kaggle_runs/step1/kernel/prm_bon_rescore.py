"""Kaggle step 1: re-score the GSM8K Best-of-N candidates with the original heads
and the LoRA arm on the re-graded labels (prepare_data.py relabel).

Inputs (private dataset huanlvpeise/prm-rerun-inputs):
  code.tar                         git archive of branch kaggle-reruns
  cache/single_eval/               frozen-encoder candidate cache (built Sep 2026)
  cache/single_eval_lora_fixed/    LoRA-encoder candidate cache
  checkpoints/{final,lr3e-5,bce,lora}/
  data/single_eval.jsonl, data/gsm8k_qwen0.5b_bon16_relabeled.jsonl

Everything is written to /kaggle/working/step1 (the only directory Kaggle keeps).
The scoring itself reads cached embeddings, as run_experiments.py does; the
encoder is used only for a small cache-consistency check at the end.
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

W = "/kaggle/working"
OUT = os.path.join(W, "step1")
REPO = "/kaggle/temp/repo"
LOG = os.path.join(OUT, "run_log.txt")
BOOT = "20000"
ALL_HEADS = ["linear", "mlp", "cnn", "gru", "attention", "attention_pe"]
os.makedirs(OUT, exist_ok=True)


def log(msg):
    line = "[{0}] {1}".format(time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, name, fatal=True):
    log("RUN " + " ".join(cmd))
    t0 = time.time()
    with open(os.path.join(OUT, "logs", name + ".log"), "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1"))
    log("  exit={0} in {1:.1f}s".format(proc.returncode, time.time() - t0))
    if proc.returncode != 0 and fatal:
        log("FATAL: {0} failed, see logs/{0}.log".format(name))
        sys.exit(1)
    return proc.returncode


def find_root():
    """Dataset root, wherever Kaggle mounted it; extracts uploaded tars if needed."""
    hits = glob.glob("/kaggle/input/**/PRM_INPUTS_ROOT", recursive=True)
    assert hits, "dataset marker not found under /kaggle/input"
    root = os.path.dirname(hits[0])
    staged = "/kaggle/temp/inputs"
    for name in ["cache/single_eval", "cache/single_eval_lora_fixed", "checkpoints/final",
                 "checkpoints/lr3e-5", "checkpoints/bce", "checkpoints/lora"]:
        src = os.path.join(root, name)
        dst = os.path.join(staged, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            os.symlink(src, dst)
        else:  # uploaded as an archive by --dir-mode
            arch = [p for p in glob.glob(src + ".*") if p.endswith((".tar", ".zip"))]
            assert arch, "missing " + src
            log("extracting " + arch[0])
            shutil.unpack_archive(arch[0], os.path.dirname(dst))
    return root, staged


def main():
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    root, staged = find_root()
    log("dataset root " + root)
    os.makedirs(REPO, exist_ok=True)
    with tarfile.open(os.path.join(root, "code.tar")) as t:
        t.extractall(REPO)
    os.makedirs(os.path.join(REPO, "cache"), exist_ok=True)
    os.makedirs(os.path.join(REPO, "data"), exist_ok=True)
    for name in ["single_eval", "single_eval_lora_fixed"]:
        os.symlink(os.path.join(staged, "cache", name), os.path.join(REPO, "cache", name))
    os.symlink(os.path.join(staged, "checkpoints"), os.path.join(REPO, "checkpoints"))
    for name in ["single_eval.jsonl", "gsm8k_qwen0.5b_bon16_relabeled.jsonl"]:
        shutil.copy(os.path.join(root, "data", name), os.path.join(REPO, "data", name))

    run(["nvidia-smi"], "nvidia_smi", fatal=False)
    run([sys.executable, "-c", "import torch, transformers, numpy; print(torch.__version__, "
         "transformers.__version__, numpy.__version__, torch.cuda.device_count())"], "versions")

    py = sys.executable
    runs = [  # name, checkpoint dir, pattern, heads, cache
        ("final", "checkpoints/final", "{head}_head.pt", ALL_HEADS, "cache/single_eval"),
        ("lr3e-5", "checkpoints/lr3e-5", "{head}_lr3e-5_head.pt", ALL_HEADS, "cache/single_eval"),
        ("bce", "checkpoints/bce", "{head}_head.pt", ["linear", "mlp", "attention"],
         "cache/single_eval"),
        ("lora", "checkpoints/lora", "{head}_head.pt", ["linear"], "cache/single_eval_lora_fixed"),
    ]
    for name, ckpt, pattern, heads, cache in runs:
        run([py, "-m", "eval.eval_bon", "--cache_dir", cache,
             "--eval_file", "data/single_eval.jsonl",
             "--source_file", "data/gsm8k_qwen0.5b_bon16_relabeled.jsonl",
             "--checkpoint_dir", ckpt, "--checkpoint_pattern", pattern, "--heads", *heads,
             "--aggs", "min", "mean", "last", "--ks", "1", "2", "4", "8", "16",
             "--subsets_per_question", "20", "--bootstrap_samples", BOOT, "--seed", "42",
             "--results_dir", os.path.join(OUT, "bon_" + name)], "bon_" + name)
        for head in heads:
            for agg in ["min", "mean", "last"]:
                run([py, "-m", "eval.eval_single_from_cache", "--cache_dir", cache,
                     "--head", head, "--checkpoint", os.path.join(ckpt, pattern.format(head=head)),
                     "--agg", agg, "--eval_file", "data/single_eval.jsonl",
                     "--calibration_fraction", "0.5", "--split_seed", "42",
                     "--results_dir", os.path.join(OUT, "single_" + name, agg)],
                    "single_{0}_{1}_{2}".format(name, head, agg))

    run([py, "-m", "analysis.holm_bon_family",
         "--run", "frozen:" + os.path.join(OUT, "bon_final", "bon_results.csv"),
         "--run", "lora:" + os.path.join(OUT, "bon_lora", "bon_results.csv"),
         "--out", os.path.join(OUT, "bon_holm_frozen_plus_lora.csv")], "holm_frozen_plus_lora")

    consistency_check(py)
    log("DONE")


def consistency_check(py):
    """Re-encode the first 64 questions (1,024 candidates) with the frozen encoder and
    with the LoRA adapter and compare to the uploaded caches. Not fatal."""
    try:
        import peft  # noqa: F401
    except ImportError:
        run([py, "-m", "pip", "install", "-q", "peft"], "pip_peft", fatal=False)
    subset = os.path.join(REPO, "data", "single_eval_first64q.jsonl")
    with open(os.path.join(REPO, "data", "single_eval.jsonl"), encoding="utf-8") as f, \
            open(subset, "w", encoding="utf-8") as g:
        for i, line in enumerate(f):
            if i >= 1024:
                break
            g.write(line)
    ok_frozen = run([py, "precompute_eval_embeddings.py", "--eval_file", subset,
                     "--cache_dir", "/kaggle/temp/check_frozen", "--batch_size", "16",
                     "--max_length", "512", "--dtype", "float16"], "check_encode_frozen",
                    fatal=False) == 0
    ok_lora = run([py, "precompute_eval_embeddings.py", "--eval_file", subset,
                   "--cache_dir", "/kaggle/temp/check_lora", "--lora_path",
                   "checkpoints/lora/adapter", "--batch_size", "16", "--max_length", "512",
                   "--dtype", "float16"], "check_encode_lora", fatal=False) == 0
    code = r'''
import glob, json, os, sys, torch
res = {}
for tag, new, old in [("frozen", "/kaggle/temp/check_frozen", "cache/single_eval"),
                      ("lora", "/kaggle/temp/check_lora", "cache/single_eval_lora_fixed")]:
    paths = sorted(glob.glob(os.path.join(new, "shard_*.pt")))
    if not paths:
        res[tag] = "not run"; continue
    cos_all, mask_equal = [], True
    for p in paths:
        a = torch.load(p, map_location="cpu"); b = torch.load(os.path.join(old, os.path.basename(p)), map_location="cpu")
        ma, mb = a["step_mask"].bool(), b["step_mask"].bool()
        if ma.shape != mb.shape or not torch.equal(ma, mb):
            mask_equal = False; continue
        x, y = a["step_hidden"].float()[ma], b["step_hidden"].float()[mb]
        cos_all.append(torch.nn.functional.cosine_similarity(x, y, dim=-1))
    c = torch.cat(cos_all) if cos_all else torch.tensor([float("nan")])
    res[tag] = {"shards": len(paths), "step_masks_equal": mask_equal, "n_steps": int(c.numel()),
                "cos_min": float(c.min()), "cos_mean": float(c.mean())}
print(json.dumps(res, indent=2))
json.dump(res, open(sys.argv[1], "w"), indent=2)
'''
    if ok_frozen or ok_lora:
        run([py, "-c", code, os.path.join(OUT, "cache_consistency.json")],
            "cache_consistency", fatal=False)


if __name__ == "__main__":
    main()
