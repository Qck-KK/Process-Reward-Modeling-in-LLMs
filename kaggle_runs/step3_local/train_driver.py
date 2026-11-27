"""Step 3 (local): train the 10 heads one after another on the question-grouped
caches, in the original order (6 bidirectional heads, then the 4 causal heads), with
the reported protocol (run_experiments.train_step: lr 1e-4, up to 30 epochs,
patience 5, seed 42, one 16-trajectory shard per step) and the original shard
loader (--loader shards; the merged in-memory store does not fit in 16 GB RAM).

After each head: held-out step metrics on the new validation cache
(eval.eval_step_metrics, same split arguments), copy of the logs into
kaggle_runs/step3_local/results/, one appended line in KAGGLE_RUNS.md, one commit.
A head whose checkpoint and efficiency file exist is skipped, so the driver can be
restarted after an interruption.

    python kaggle_runs/step3_local/train_driver.py --work F:/PRM-kaggle-data/step3/repo
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))  # the git checkout (kaggle-reruns)
ORDER = ["linear", "mlp", "cnn", "gru", "attention", "attention_pe",
         "cnn_causal", "gru_causal", "attention_causal", "attention_pe_causal"]


def log(msg):
    print("[{0}] {1}".format(time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True, help="copy of the code with cache/ and data/ linked")
    a.add_argument("--heads", nargs="+", default=ORDER)
    a.add_argument("--groups", nargs="+", default=None,
                   help="ablation groups of run_experiments (bce zeta seeds lr long) instead of --heads")
    a.add_argument("--no_commit", action="store_true")
    args = a.parse_args()
    sys.path.insert(0, args.work)
    os.chdir(args.work)
    import run_experiments as rx  # noqa: E402

    jobs = []  # (label, head, cmd, done, save, out, dest)
    if args.groups:
        # Ablations, in run_experiments order (bce, zeta, seeds, lr, long).
        for cmd, done in rx.training_steps(args.groups):
            head = cmd[cmd.index("--head") + 1]
            save = cmd[cmd.index("--save_path") + 1]
            out = cmd[cmd.index("--results_dir") + 1]
            kind = os.path.basename(os.path.dirname(save))
            tag = os.path.basename(save)[:-len("_head.pt")]
            label = "{0}/{1}".format(kind, tag)
            jobs.append((label, head, cmd, done, save, out,
                         os.path.join(HERE, "results", "ablations", kind, tag)))
    else:
        for head in args.heads:
            causal = head.endswith("_causal")
            save = "{0}/{1}_head.pt".format(rx.CAUSAL_CKPT, head) if causal else rx.final(head)
            out = os.path.join(rx.CAUSAL_OUT, "train") if causal else rx.FINAL_OUT
            cmd, done = rx.train_step(head, save, out)
            jobs.append((head, head, cmd, done, save, out, os.path.join(HERE, "results", head)))
    for label, head, cmd, done, save, out, dest in jobs:
        cmd = cmd + ["--loader", "shards"]
        logname = label.replace("/", "__")
        os.makedirs(os.path.dirname(save), exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        if all(os.path.exists(p) for p in done):
            log("skip {0}: already trained".format(label))
            continue
        log("START {0}: {1}".format(label, " ".join(cmd)))
        t0 = time.time()
        with open(os.path.join("logs", "train_{0}.log".format(logname)), "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                  env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
        wall = (time.time() - t0) / 60
        log("END {0}: exit={1} wall={2:.1f} min".format(label, code, wall))
        if code != 0:
            log("FATAL: {0} failed, see {1}/logs/train_{2}.log; stopping".format(label, args.work, logname))
            sys.exit(1)

        metrics_dir = os.path.join("results_step3_per_head", *label.split("/")[:-1])
        mcode = subprocess.run([sys.executable, "-m", "eval.eval_step_metrics", "--cache_dir",
                                rx.VAL_CACHE, "--head", head, "--checkpoint", save, *rx.SPLIT,
                                "--results_dir", metrics_dir],
                               stdout=open(os.path.join("logs", "stepmetrics_{0}.log".format(logname)),
                                           "w", encoding="utf-8"),
                               stderr=subprocess.STDOUT).returncode
        eff = json.load(open(os.path.join(out, head + "_efficiency.json")))
        os.makedirs(dest, exist_ok=True)
        for name in (head + "_efficiency.json", head + "_loss_history.json"):
            if os.path.exists(os.path.join(out, name)):
                shutil.copy(os.path.join(out, name), dest)
        shutil.copy(os.path.join("logs", "train_{0}.log".format(logname)), dest)
        sm = None
        if mcode == 0:
            shutil.copy(os.path.join(metrics_dir, head + "_step_metrics.json"), dest)
            sm = json.load(open(os.path.join(metrics_dir, head + "_step_metrics.json")))
        line = ("| {0} | {1} | {2} | {3} | {4:.0f} s ({5:.1f} min wall) | {6:.4f} | {7} | {8} |".format(
            label, eff["epochs"], eff.get("best_epoch", "–"), eff.get("stopped_early", "–"),
            eff["total_train_time_sec"], wall, eff["final_eval_loss"],
            "{0:.4f}".format(sm["step_roc_auc"]) if sm else "eval failed (exit {0})".format(mcode),
            "{0:.4f}".format(sm["step_average_precision"]) if sm else "–"))
        with open(os.path.join(REPO, "KAGGLE_RUNS.md"), "a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")
        log("RESULT " + line)
        if not args.no_commit:
            subprocess.run(["git", "add", "KAGGLE_RUNS.md", os.path.relpath(dest, REPO)], cwd=REPO,
                           check=True)
            subprocess.run(["git", "commit", "-q", "-m",
                            "Step 3 local: trained {0} on the question-grouped split".format(label)],
                           cwd=REPO, check=True)
            log("committed " + label)
    log("ALL DONE")


if __name__ == "__main__":
    main()
