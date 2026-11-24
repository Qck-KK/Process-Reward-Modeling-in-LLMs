"""Kaggle step 3, session A: question-grouped Math-Shepherd split, then encode the
training set on both T4s (one half each) and the validation set.

Writes to /kaggle/working/step3 (kept by Kaggle, read by the training kernel):
  data/train.jsonl, data/val.jsonl      grouped split (prepare_data.py split, defaults)
  cache/train_grouped/shard_*.pt        training cache, part 0 then part 1 renumbered
  cache/val_grouped/shard_*.pt          validation cache
  split_log.txt, logs/*, encode_summary.json
Same encoder settings as the reported caches: Qwen/Qwen2.5-0.5B, fp16, batch 16,
max_length 512.
"""
import glob
import json
import os
import subprocess
import sys
import tarfile
import time

W = "/kaggle/working/step3"
REPO = "/kaggle/temp/repo"
DEADLINE_H = 5.0  # hard stop for the encoders, keeps the session inside the budget
os.makedirs(os.path.join(W, "logs"), exist_ok=True)
T0 = time.time()


def log(msg):
    line = "[{0}] {1}".format(time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(W, "run_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, name, env=None):
    log("RUN " + " ".join(cmd))
    with open(os.path.join(W, "logs", name + ".log"), "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))).returncode
    log("  exit={0}".format(code))
    if code != 0:
        log("FATAL: " + name)
        sys.exit(1)


def main():
    marker = glob.glob("/kaggle/input/**/PRM_INPUTS_ROOT", recursive=True)
    assert marker, "dataset marker not found"
    os.makedirs(REPO, exist_ok=True)
    with tarfile.open(os.path.join(os.path.dirname(marker[0]), "code.tar")) as t:
        t.extractall(REPO)
    run(["nvidia-smi"], "nvidia_smi")
    data = os.path.join(W, "data")
    os.makedirs(data, exist_ok=True)
    train, val = os.path.join(data, "train.jsonl"), os.path.join(data, "val.jsonl")
    run([sys.executable, "prepare_data.py", "split", "--train_out", train, "--val_out", val],
        "split")
    run([sys.executable, "prepare_data.py", "overlap", "--train", train, "--val", val],
        "overlap")

    with open(train, encoding="utf-8") as f:
        rows = f.readlines()
    cut = (len(rows) // 2) // 16 * 16
    halves = []
    for i, part in enumerate([rows[:cut], rows[cut:]]):
        path = "/kaggle/temp/train_part{0}.jsonl".format(i)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(part)
        halves.append((path, len(part)))
    log("train rows {0:,}: part0 {1:,}, part1 {2:,}".format(len(rows), halves[0][1], halves[1][1]))
    del rows

    enc = ["--batch_size", "16", "--max_length", "512", "--dtype", "float16"]
    procs = []
    for gpu in (0, 1):
        cmd = [sys.executable, "precompute_embeddings.py", "--train_file", halves[gpu][0],
               "--cache_dir", "/kaggle/temp/cache_part{0}".format(gpu), *enc]
        if gpu == 1:  # the validation set follows part 1 on the same GPU
            cmd = ["bash", "-c", " ".join(cmd) + " && " + " ".join(
                [sys.executable, "precompute_embeddings.py", "--train_file", val,
                 "--cache_dir", os.path.join(W, "cache", "val_grouped"), *enc])]
        log("START gpu{0}: {1}".format(gpu, " ".join(cmd)))
        f = open(os.path.join(W, "logs", "encode_gpu{0}.log".format(gpu)), "w", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, PYTHONUNBUFFERED="1",
                                                CUDA_VISIBLE_DEVICES=str(gpu))), f, time.time()))
    times = {}
    while any(p.poll() is None for p, _, _ in procs):
        if time.time() - T0 > DEADLINE_H * 3600:
            for p, _, _ in procs:
                p.kill()
            log("FATAL: encoding passed the {0} h deadline, killed".format(DEADLINE_H))
            sys.exit(1)
        time.sleep(30)
    for gpu, (p, f, t) in enumerate(procs):
        f.close()
        times["gpu{0}_exit".format(gpu)] = p.returncode
        log("gpu{0} exit={1}".format(gpu, p.returncode))
    if any(p.returncode != 0 for p, _, _ in procs):
        log("FATAL: an encoder failed")
        sys.exit(1)

    out = os.path.join(W, "cache", "train_grouped")
    os.makedirs(out, exist_ok=True)
    n = 0
    for gpu in (0, 1):
        part = "/kaggle/temp/cache_part{0}".format(gpu)
        for path in sorted(glob.glob(os.path.join(part, "shard_*.pt"))):
            os.replace(path, os.path.join(out, "shard_{0:06d}.pt".format(n)))
            n += 1
    os.replace("/kaggle/temp/cache_part0/hidden_size.txt", os.path.join(out, "hidden_size.txt"))
    summary = {"train_rows": halves[0][1] + halves[1][1], "part_rows": [h[1] for h in halves],
               "train_shards": n,
               "val_shards": len(glob.glob(os.path.join(W, "cache", "val_grouped", "shard_*.pt"))),
               "session_minutes": (time.time() - T0) / 60, **times}
    json.dump(summary, open(os.path.join(W, "encode_summary.json"), "w"), indent=2)
    log("SUMMARY " + json.dumps(summary))
    log("DONE")


if __name__ == "__main__":
    main()
