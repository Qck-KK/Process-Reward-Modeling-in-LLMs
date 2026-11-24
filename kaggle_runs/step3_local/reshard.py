"""Build the question-grouped caches from the old caches (no encoding).

Pass 1 streams the old shards in order into one flat fp16 store of real steps
(`steps.f16`, [total_steps, hidden]) plus, per old kept row, its offset, step count
and labels. Pass 2 writes new shards of 16 trajectories in the new split's file
order (the order precompute_embeddings.py would have used), with the same layout
as the encoder writes: step_hidden [16, max_steps, H] fp16 zero-padded, step_mask
bool, labels long padded with -100.

    python kaggle_runs/step3_local/reshard.py --mapping_dir DIR/check \
        --old_train_cache ... --old_val_cache ... --work DIR/flat --out_train ... --out_val ...
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch


def log(msg):
    print("[{0}] {1}".format(time.strftime("%H:%M:%S"), msg), flush=True)


def flatten(caches, work):
    """Old shards -> flat store. Returns per-source arrays (offset, n_steps, labels list)."""
    meta, total = {}, 0
    # First count the steps so the memmap can be sized.
    counts = {}
    for src, cache in caches.items():
        n = len([f for f in os.listdir(cache) if f.startswith("shard_")])
        c = []
        for s in range(n):
            m = torch.load(os.path.join(cache, "shard_{0:06d}.pt".format(s)), map_location="cpu",
                           weights_only=True)["step_mask"].bool()
            c.extend(int(x) for x in m.sum(1))
        counts[src] = (n, np.array(c, dtype=np.int64))
        total += int(counts[src][1].sum())
        log("counted {0}: {1} shards, {2:,} rows, {3:,} steps".format(
            src, n, len(c), int(counts[src][1].sum())))
    hidden = int(open(os.path.join(caches[0], "hidden_size.txt")).read().strip())
    store = np.lib.format.open_memmap(os.path.join(work, "steps.npy"), mode="w+",
                                      dtype=np.float16, shape=(total, hidden))
    pos = 0
    for src, cache in caches.items():
        n, cnt = counts[src]
        offsets = np.zeros(len(cnt), dtype=np.int64)
        labels, j = [], 0
        for s in range(n):
            sh = torch.load(os.path.join(cache, "shard_{0:06d}.pt".format(s)), map_location="cpu",
                            weights_only=True)
            assert sh["step_hidden"].dtype == torch.float16, sh["step_hidden"].dtype
            mask = sh["step_mask"].bool()
            for b in range(mask.shape[0]):
                k = int(mask[b].sum())
                assert k == cnt[j]
                # Steps are left-aligned: mask is True on [:k].
                assert bool(mask[b, :k].all())
                store[pos:pos + k] = sh["step_hidden"][b, :k].numpy()
                offsets[j] = pos
                labels.append(sh["labels"][b].tolist())
                pos += k
                j += 1
            if s % 5000 == 0:
                log("  flatten {0} shard {1}/{2}".format(src, s, n))
        meta[src] = (offsets, cnt, labels)
    store.flush()
    assert pos == total
    return store, meta


def write_split(mapping, store, meta, out):
    os.makedirs(out, exist_ok=True)
    n_shards = 0
    for start in range(0, len(mapping), 16):
        rows = mapping[start:start + 16]
        ks = [int(meta[s][1][j]) for s, j in rows]
        max_steps = max(max(ks), 1)
        lab_w = max(max(len(meta[s][2][j]) for s, j in rows), 1)
        # The encoder sizes labels to the batch's max step count.
        width = max_steps
        hidden = np.zeros((len(rows), max_steps, store.shape[1]), dtype=np.float16)
        mask = torch.zeros(len(rows), max_steps, dtype=torch.bool)
        labels = torch.full((len(rows), width), -100, dtype=torch.long)
        for b, (s, j) in enumerate(rows):
            k, off = ks[b], int(meta[s][0][j])
            hidden[b, :k] = store[off:off + k]
            mask[b, :k] = True
            lab = [x for x in meta[s][2][j] if x != -100]
            assert len(lab) <= width, (lab_w, width)
            labels[b, :len(lab)] = torch.tensor(lab, dtype=torch.long)
        torch.save({"step_hidden": torch.from_numpy(hidden), "step_mask": mask, "labels": labels},
                   os.path.join(out, "shard_{0:06d}.pt".format(n_shards)))
        n_shards += 1
        if n_shards % 5000 == 0:
            log("  wrote {0} shards to {1}".format(n_shards, out))
    return n_shards


def main():
    a = argparse.ArgumentParser()
    for k in ("mapping_dir", "old_train_cache", "old_val_cache", "work", "out_train", "out_val"):
        a.add_argument("--" + k, required=True)
    args = a.parse_args()
    os.makedirs(args.work, exist_ok=True)
    t0 = time.time()
    caches = {0: args.old_train_cache, 1: args.old_val_cache}
    store, meta = flatten(caches, args.work)
    log("flat store done in {0:.1f} min".format((time.time() - t0) / 60))
    summary = {}
    for name, out in (("train", args.out_train), ("val", args.out_val)):
        mapping = np.load(os.path.join(args.mapping_dir, "mapping_{0}.npy".format(name)))
        n = write_split(mapping, store, meta, out)
        shutil.copy(os.path.join(args.old_train_cache, "hidden_size.txt"),
                    os.path.join(out, "hidden_size.txt"))
        summary[name] = {"rows": int(len(mapping)), "shards": n,
                         "steps": int(sum(int(meta[s][1][j]) for s, j in mapping))}
        log("{0}: {1}".format(name, summary[name]))
    summary["minutes"] = (time.time() - t0) / 60
    json.dump(summary, open(os.path.join(args.work, "reshard_summary.json"), "w"), indent=2)
    log("DONE " + json.dumps(summary))


if __name__ == "__main__":
    main()
