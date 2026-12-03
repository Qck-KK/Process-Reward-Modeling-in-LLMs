"""Kaggle step 3, sessions B and C: train reward heads on the question-grouped
caches, one queue of heads per T4, then (optionally) run the evaluation chain.

The session is chosen by CONFIG below (filled in by make_kernels.py):
  {"tag": "B", "gpu_queues": [[...], [...]], "eval_groups": [], "deadline_h": 9.0}
Head training uses run_experiments.train_step, i.e. the reported protocol
(lr 1e-4, up to 30 epochs, patience 5, seed 42, one 16-trajectory cached shard
per optimiser step; --batch_size is not set). The only addition is
--merged_cache/--mmap so the two processes share one memory-mapped store.

Inputs: dataset huanlvpeise/prm-rerun-inputs (code.tar, BoN cache, relabeled
data), the output of the encode kernel (grouped split and caches), and for
session C the output of session B (bidirectional checkpoints and training logs).
Outputs under /kaggle/working/step3: checkpoints/, results_final/, results_causal/.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

CONFIG = None  # replaced per session by make_kernels.py
W = "/kaggle/working/step3"
REPO = "/kaggle/temp/repo"
MERGED = "/kaggle/temp/train_grouped_merged.pt"
T0 = time.time()
os.makedirs(os.path.join(W, "logs"), exist_ok=True)


def log(msg):
    line = "[{0}] {1}".format(time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(W, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def find_one(pattern):
    hits = sorted(glob.glob("/kaggle/input/**/" + pattern, recursive=True))
    assert hits, "not found under /kaggle/input: " + pattern
    return hits[0]


def sh(cmd, name):
    log("RUN " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    with open(os.path.join(W, "logs", name + ".log"), "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=REPO, shell=isinstance(cmd, str), stdout=f,
                              stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1")).returncode
    log("  exit={0}".format(code))
    return code


def setup(cfg):
    root = os.path.dirname(find_one("PRM_INPUTS_ROOT"))
    os.makedirs(REPO, exist_ok=True)
    with tarfile.open(os.path.join(root, "code.tar")) as t:
        t.extractall(REPO)
    train_cache = os.path.dirname(find_one("train_grouped/hidden_size.txt"))
    val_cache = os.path.dirname(find_one("val_grouped/hidden_size.txt"))
    split_data = os.path.dirname(find_one("step3/data/val.jsonl"))
    for d in ("cache", "data"):
        os.makedirs(os.path.join(REPO, d), exist_ok=True)
    links = {"cache/train_fixed": train_cache, "cache/val_fixed": val_cache,
             "cache/single_eval": os.path.join(root, "cache", "single_eval"),
             "data/val.jsonl": os.path.join(split_data, "val.jsonl")}
    for name in ("single_eval.jsonl", "gsm8k_qwen0.5b_bon16_relabeled.jsonl"):
        links["data/" + name] = os.path.join(root, "data", name)
    for dst, src in links.items():
        os.symlink(src, os.path.join(REPO, dst))
    for d in ("checkpoints", "results_final", "results_causal"):
        os.makedirs(os.path.join(W, d), exist_ok=True)
        os.symlink(os.path.join(W, d), os.path.join(REPO, d))
    if cfg.get("previous_session"):
        # Session C: bidirectional checkpoints and training logs from session B.
        prev = os.path.dirname(os.path.dirname(find_one("step3/checkpoints/final/linear_head.pt")))
        prev = os.path.dirname(prev)  # .../step3
        shutil.copytree(os.path.join(prev, "checkpoints", "final"),
                        os.path.join(W, "checkpoints", "final"), dirs_exist_ok=True)
        shutil.copytree(os.path.join(prev, "results_final"), os.path.join(W, "results_final"),
                        dirs_exist_ok=True)
        log("copied session-B checkpoints and logs from " + prev)
    log("train cache {0}\nval cache {1}".format(train_cache, val_cache))
    sh("nvidia-smi; free -g; df -h /kaggle/temp /kaggle/working", "env")


def train(cfg):
    sys.path.insert(0, REPO)
    import run_experiments as rx  # noqa: E402

    if not os.path.exists(MERGED):
        code = sh([sys.executable, "-c",
                   "from cached_steps import CachedSteps; "
                   "s = CachedSteps.from_cache_dir('cache/train_fixed', {0!r}); "
                   "print(s.n_trajectories, s.n_shards, s.hidden_size)".format(MERGED)],
                  "merge_cache")
        if code != 0:
            log("FATAL: could not build the merged cache")
            sys.exit(1)
    sh("free -g; ls -la " + MERGED, "after_merge")

    def command(head):
        causal = head.endswith("_causal")
        save = ("{0}/{1}_head.pt".format(rx.CAUSAL_CKPT, head) if causal else rx.final(head))
        out = os.path.join(rx.CAUSAL_OUT, "train") if causal else rx.FINAL_OUT
        cmd, done = rx.train_step(head, save, out)
        return cmd + ["--merged_cache", MERGED, "--mmap"], done

    queues = [list(q) for q in cfg["gpu_queues"]]
    running = {}  # gpu -> (head, Popen, file, start)
    times = {}
    deadline = cfg["deadline_h"] * 3600
    while queues[0] or queues[1] or running:
        for gpu in (0, 1):
            if gpu not in running and queues[gpu]:
                head = queues[gpu].pop(0)
                cmd, done = command(head)
                if all(os.path.exists(p) for p in done):
                    log("skip {0}: already trained".format(head))
                    continue
                f = open(os.path.join(W, "logs", "train_{0}.log".format(head)), "w",
                         encoding="utf-8")
                log("START gpu{0} {1}: {2}".format(gpu, head, " ".join(cmd)))
                p = subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1",
                                              CUDA_VISIBLE_DEVICES=str(gpu)))
                running[gpu] = (head, p, f, time.time())
        for gpu, (head, p, f, start) in list(running.items()):
            if p.poll() is not None:
                f.close()
                times[head] = {"gpu": gpu, "exit": p.returncode,
                               "wall_min": (time.time() - start) / 60}
                log("END gpu{0} {1}: exit={2} wall={3:.1f} min".format(
                    gpu, head, p.returncode, times[head]["wall_min"]))
                del running[gpu]
        if time.time() - T0 > deadline:
            for gpu, (head, p, f, start) in running.items():
                p.kill()
                f.close()
                times[head] = {"gpu": gpu, "exit": "killed at deadline",
                               "wall_min": (time.time() - start) / 60}
                log("KILLED gpu{0} {1} at the {2} h deadline".format(gpu, head, cfg["deadline_h"]))
            running = {}
            for gpu in (0, 1):
                for head in queues[gpu]:
                    times[head] = {"gpu": gpu, "exit": "not started (deadline)"}
            queues = [[], []]
        time.sleep(20)
    json.dump(times, open(os.path.join(W, "train_times_{0}.json".format(cfg["tag"])), "w"),
              indent=2)
    return all(t["exit"] == 0 for t in times.values())


def main():
    cfg = CONFIG
    log("config " + json.dumps(cfg))
    setup(cfg)
    ok = train(cfg) if any(cfg["gpu_queues"]) else True
    if not ok:
        log("FATAL: a head did not finish; evaluation skipped")
        sys.exit(1)
    if cfg.get("eval_groups"):
        remaining = cfg["deadline_h"] * 3600 - (time.time() - T0)
        log("evaluation, {0:.1f} h left before the deadline".format(remaining / 3600))
        code = sh("timeout {0} {1} run_experiments.py --only {2} --bootstrap_samples {3}".format(
            int(max(remaining, 60)), sys.executable, " ".join(cfg["eval_groups"]),
            cfg.get("bootstrap_samples", 20000)), "eval")
        if code != 0:
            log("FATAL: evaluation failed or hit the deadline (exit {0})".format(code))
            sys.exit(1)
    log("DONE in {0:.1f} min".format((time.time() - T0) / 60))


if __name__ == "__main__":
    main()
