"""Step 1 run locally: the same re-scoring commands as kernel/prm_bon_rescore.py,
reading the staged inputs (cached embeddings + head weights) directly.

No encoding happens here. eval.eval_bon and eval.eval_single_from_cache read cached
hidden states and head weights; analysis.holm_bon_family reads CSVs. The kernel's
optional cache-consistency check (which re-encodes 1,024 candidates) is left out.

    python kaggle_runs/step1/run_local.py --inputs F:/PRM-kaggle-upload/prm-rerun-inputs
"""
import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALL_HEADS = ["linear", "mlp", "cnn", "gru", "attention", "attention_pe"]
BOOT = "20000"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", default=os.path.join(REPO, "kaggle_runs", "step1", "output_local"))
    a = p.parse_args()
    I, OUT = a.inputs, a.out
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    LOG = os.path.join(OUT, "run_log.txt")

    def log(msg):
        line = "[{0}] {1}".format(time.strftime("%H:%M:%S"), msg)
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def run(cmd, name):
        log("RUN " + " ".join(cmd))
        t0 = time.time()
        with open(os.path.join(OUT, "logs", name + ".log"), "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
        log("  exit={0} in {1:.1f}s".format(code, time.time() - t0))
        if code != 0:
            log("FATAL: {0} failed, see logs/{0}.log".format(name))
            sys.exit(1)

    T0 = time.time()
    py = sys.executable
    run([py, "-c", "import torch; print(torch.__version__, torch.cuda.is_available(), "
         "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"], "versions")
    evalf = os.path.join(I, "data", "single_eval.jsonl")
    src = os.path.join(I, "data", "gsm8k_qwen0.5b_bon16_relabeled.jsonl")
    runs = [
        ("final", "checkpoints/final", "{head}_head.pt", ALL_HEADS, "cache/single_eval"),
        ("lr3e-5", "checkpoints/lr3e-5", "{head}_lr3e-5_head.pt", ALL_HEADS, "cache/single_eval"),
        ("bce", "checkpoints/bce", "{head}_head.pt", ["linear", "mlp", "attention"],
         "cache/single_eval"),
        ("lora", "checkpoints/lora", "{head}_head.pt", ["linear"], "cache/single_eval_lora_fixed"),
    ]
    for name, ckpt, pattern, heads, cache in runs:
        ckpt, cache = os.path.join(I, ckpt), os.path.join(I, cache)
        run([py, "-m", "eval.eval_bon", "--cache_dir", cache, "--eval_file", evalf,
             "--source_file", src, "--checkpoint_dir", ckpt, "--checkpoint_pattern", pattern,
             "--heads", *heads, "--aggs", "min", "mean", "last", "--ks", "1", "2", "4", "8", "16",
             "--subsets_per_question", "20", "--bootstrap_samples", BOOT, "--seed", "42",
             "--results_dir", os.path.join(OUT, "bon_" + name)], "bon_" + name)
        for head in heads:
            for agg in ["min", "mean", "last"]:
                run([py, "-m", "eval.eval_single_from_cache", "--cache_dir", cache,
                     "--head", head, "--checkpoint", os.path.join(ckpt, pattern.format(head=head)),
                     "--agg", agg, "--eval_file", evalf, "--calibration_fraction", "0.5",
                     "--split_seed", "42", "--results_dir", os.path.join(OUT, "single_" + name, agg)],
                    "single_{0}_{1}_{2}".format(name, head, agg))
    run([py, "-m", "analysis.holm_bon_family",
         "--run", "frozen:" + os.path.join(OUT, "bon_final", "bon_results.csv"),
         "--run", "lora:" + os.path.join(OUT, "bon_lora", "bon_results.csv"),
         "--out", os.path.join(OUT, "bon_holm_frozen_plus_lora.csv")], "holm_frozen_plus_lora")
    log("DONE in {0:.1f} min".format((time.time() - T0) / 60))


if __name__ == "__main__":
    main()
