
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

from dataset import MathShepherdStepDataset, collate_fn
from eval.eval_utils import get_device
from pqm_loss import pqm_loss


def build_model(model_name, step_token, lora_r, lora_alpha, lora_dropout, device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": [step_token]}
    )
    step_token_id = tokenizer.convert_tokens_to_ids(step_token)

    base = AutoModel.from_pretrained(model_name, dtype=torch.float32)
    if added > 0:
        base.resize_token_embeddings(len(tokenizer))

    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(base, config).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    head = nn.Linear(base.config.hidden_size, 1).to(device)
    return tokenizer, model, head, step_token_id, base.config.hidden_size


def gather_step_states(hidden, input_ids, step_token_id):
    is_step = input_ids.eq(step_token_id)
    counts = is_step.sum(dim=1)
    max_steps = max(int(counts.max().item()), 1)
    batch = hidden.shape[0]
    step_hidden = hidden.new_zeros(batch, max_steps, hidden.shape[-1])
    step_mask = torch.zeros(batch, max_steps, dtype=torch.bool, device=hidden.device)
    for row in range(batch):
        idx = is_step[row].nonzero(as_tuple=True)[0][:max_steps]
        if idx.numel():
            step_hidden[row, :idx.numel()] = hidden[row, idx]
            step_mask[row, :idx.numel()] = True
    return step_hidden, step_mask


def align_labels(labels, step_mask):
    n_steps = step_mask.shape[1]
    if labels.shape[1] < n_steps:
        labels = torch.nn.functional.pad(
            labels, (0, n_steps - labels.shape[1]), value=-100
        )
    elif labels.shape[1] > n_steps:
        labels = labels[:, :n_steps]
    return labels.masked_fill(~step_mask, -100)


RESUME_FILE = "resume_state.pt"


def epoch_order(n, seed, epoch):
    """The shuffled record order of one epoch, a pure function of (seed, epoch), so a
    resumed run can skip exactly the batches that were already trained."""
    generator = torch.Generator().manual_seed(seed * 1000003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def rng_state():
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate()}


def set_rng_state(state):
    # torch.load(map_location="cuda") moves these ByteTensors to the GPU; the setters
    # need them on the CPU.
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_resume_state(path, model, head, optimizer, scaler, progress):
    """Everything needed to continue mid-epoch, written atomically."""
    state = {"adapter": get_peft_model_state_dict(model), "head": head.state_dict(),
             "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
             "rng": rng_state(), "progress": progress}
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--val_cache_dir", default=None,
                        help="Unused during training; kept for protocol symmetry.")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--step_token", default="ки")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--zeta", type=float, default=4.0)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_records", type=int, default=0,
                        help="Smoke-test cap on trajectories; 0 uses all.")
    parser.add_argument("--log_every", type=int, default=200)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--save_every", type=int, default=0,
                        help="Write a resumable checkpoint every N batches (0: only at "
                             "epoch ends and when --time_budget_min runs out).")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from <save_dir>/resume_state.pt if it exists.")
    parser.add_argument("--time_budget_min", type=float, default=0,
                        help="Save a resumable checkpoint and exit (code 3) once this "
                             "process has trained this many minutes; 0 = no limit.")
    parser.add_argument("--stop_after_batches", type=int, default=0,
                        help="Testing: save and exit (code 3) after this many batches "
                             "in this process.")
    parser.add_argument("--max_grad_norm", type=float, default=0,
                        help="Clip the global gradient norm (adapter + head) to this value "
                             "after unscaling; 0 = no clipping (the reported setting).")
    parser.add_argument("--device", default=None,
                        help="Default: CUDA, then MPS, then CPU. fp16 autocast and loss "
                             "scaling are used on CUDA only.")
    args = parser.parse_args()
    args.device = get_device(args.device)
    use_amp = args.device == "cuda"

    torch.manual_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    tokenizer, model, head, step_token_id, hidden_size = build_model(
        args.model_name, args.step_token, args.lora_r, args.lora_alpha,
        args.lora_dropout, args.device
    )
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("[lora] trainable {0:,} adapter params + {1:,} head params".format(
        n_lora, sum(p.numel() for p in head.parameters())))

    dataset = MathShepherdStepDataset(args.train_file, step_token=args.step_token)
    if args.max_records:
        dataset.records = dataset.records[:args.max_records]
    print("[lora] {0:,} trajectories from {1}".format(len(dataset), args.train_file))

    n_batches = (len(dataset) + args.batch_size - 1) // args.batch_size
    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    clip_params = [p for p in params if p.requires_grad]
    scaler = torch.amp.GradScaler(args.device, enabled=use_amp)

    resume_path = os.path.join(args.save_dir, RESUME_FILE)
    progress = {"epoch": 0, "batch": 0, "running": 0.0, "seen": 0, "window": 0.0,
                "window_n": 0, "elapsed_sec": 0.0,
                "history": {"epoch": [], "train_loss": [], "step": [], "step_loss": []},
                "n_records": len(dataset), "batch_size": args.batch_size, "seed": args.seed,
                "max_grad_norm": args.max_grad_norm, "n_clipped": 0, "max_norm_seen": 0.0,
                "window_clipped": 0, "window_max_norm": 0.0}
    if args.resume and os.path.exists(resume_path):
        state = torch.load(resume_path, map_location=args.device, weights_only=False)
        # Older resume states have no clipping fields: they were unclipped runs.
        for key, default in (("max_grad_norm", 0), ("n_clipped", 0), ("max_norm_seen", 0.0),
                             ("window_clipped", 0), ("window_max_norm", 0.0)):
            state["progress"].setdefault(key, default)
        for key in ("n_records", "batch_size", "seed", "max_grad_norm"):
            if state["progress"][key] != progress[key]:
                raise ValueError("resume state has {0}={1}, this run {2}".format(
                    key, state["progress"][key], progress[key]))
        set_peft_model_state_dict(model, state["adapter"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        set_rng_state(state["rng"])
        progress = state["progress"]
        print("[lora] resumed from {0}: epoch {1}, batch {2}/{3}".format(
            resume_path, progress["epoch"] + 1, progress["batch"], n_batches), flush=True)
    history = progress["history"]

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time() - progress["elapsed_sec"]
    process_start, process_batches = time.time(), 0

    def checkpoint():
        progress["elapsed_sec"] = time.time() - start
        save_resume_state(resume_path, model, head, optimizer, scaler, progress)

    for epoch in range(progress["epoch"], args.epochs):
        model.train()
        head.train()
        order = epoch_order(len(dataset), args.seed, epoch)
        first = progress["batch"]
        loader = DataLoader(
            Subset(dataset, order[first * args.batch_size:]), batch_size=args.batch_size,
            shuffle=False, num_workers=0,
            # Its own generator: creating an iterator otherwise draws a base seed from
            # the global RNG, which would shift dropout after a resume.
            generator=torch.Generator().manual_seed(args.seed),
            collate_fn=lambda b: collate_fn(b, tokenizer, max_length=args.max_length),
        )
        for offset, batch in enumerate(loader):
            batch_index = first + offset
            input_ids = batch["input_ids"].to(args.device)
            attention_mask = batch["attention_mask"].to(args.device)
            labels = batch["labels"].to(args.device)
            with torch.amp.autocast(args.device, dtype=torch.float16, enabled=use_amp):
                hidden = model(input_ids=input_ids,
                               attention_mask=attention_mask).last_hidden_state
                step_hidden, step_mask = gather_step_states(
                    hidden, input_ids, step_token_id
                )
                q_values = head(step_hidden).squeeze(-1)
            loss = pqm_loss(q_values.float(),
                            align_labels(labels, step_mask), zeta=args.zeta)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            if args.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_(clip_params, args.max_grad_norm))
                # A non-finite norm is an fp16 overflow: scaler.step skips that update.
                if np.isfinite(norm):
                    progress["window_max_norm"] = max(progress["window_max_norm"], norm)
                    progress["max_norm_seen"] = max(progress["max_norm_seen"], norm)
                    if norm > args.max_grad_norm:
                        progress["n_clipped"] += 1
                        progress["window_clipped"] += 1
            scaler.step(optimizer)
            scaler.update()

            size = input_ids.shape[0]
            progress["running"] += loss.item() * size
            progress["seen"] += size
            progress["window"] += loss.item() * size
            progress["window_n"] += size
            progress["batch"] = batch_index + 1
            process_batches += 1
            if (batch_index + 1) % args.log_every == 0:
                window_loss = progress["window"] / max(progress["window_n"], 1)
                clip_note = ("  clipped={0}/{1} max_norm={2:.3f}".format(
                    progress["window_clipped"], args.log_every, progress["window_max_norm"])
                    if args.max_grad_norm > 0 else "")
                print("[epoch {0}/{1}] batch {2}/{3}  loss={4:.4f}  "
                      "elapsed={5:.1f}min{6}".format(
                          epoch + 1, args.epochs, batch_index + 1, n_batches,
                          window_loss, (time.time() - start) / 60, clip_note),
                      flush=True)
                progress["window_clipped"], progress["window_max_norm"] = 0, 0.0
                history["step"].append(epoch + (batch_index + 1) / n_batches)
                history["step_loss"].append(window_loss)
                progress["window"], progress["window_n"] = 0.0, 0
            out_of_time = (args.time_budget_min
                           and time.time() - process_start > args.time_budget_min * 60)
            stop = args.stop_after_batches and process_batches >= args.stop_after_batches
            if batch_index + 1 < n_batches and (out_of_time or stop):
                checkpoint()
                print("[lora] saved resumable state at epoch {0}, batch {1}/{2} -> {3}; "
                      "rerun with --resume".format(epoch + 1, batch_index + 1, n_batches,
                                                   resume_path), flush=True)
                raise SystemExit(3)
            if args.save_every and (batch_index + 1) % args.save_every == 0:
                checkpoint()
        epoch_loss = progress["running"] / max(progress["seen"], 1)
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(epoch_loss)
        print("[epoch {0}/{1}] train_loss={2:.4f}  elapsed={3:.1f}min".format(
            epoch + 1, args.epochs, epoch_loss, (time.time() - start) / 60), flush=True)
        progress.update(epoch=epoch + 1, batch=0, running=0.0, seen=0, window=0.0, window_n=0)

        model.save_pretrained(os.path.join(args.save_dir, "adapter"))
        torch.save(head.state_dict(), os.path.join(args.save_dir, "value_head.pt"))
        # The same weights under reward_heads.LinearHead's parameter names.
        torch.save({"proj." + k: v for k, v in head.state_dict().items()},
                   os.path.join(args.save_dir, "linear_head.pt"))
        checkpoint()

    elapsed = time.time() - start
    summary = {
        "train_file": args.train_file,
        "n_trajectories": len(dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "lr": args.lr,
        "zeta": args.zeta,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "seed": args.seed,
        "max_grad_norm": args.max_grad_norm,
        "n_clipped_steps": progress["n_clipped"],
        "max_grad_norm_seen": progress["max_norm_seen"],
        "n_lora_params": n_lora,
        "total_train_time_sec": elapsed,
        "peak_mem_mb": (torch.cuda.max_memory_allocated() / 2 ** 20
                        if args.device == "cuda" else None),
        "final_train_loss": history["train_loss"][-1] if history["train_loss"] else None,
        "history": history,
    }
    with open(os.path.join(args.results_dir, "lora_training.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("[lora] done in {0:.1f}min -> {1}".format(elapsed / 60, args.save_dir))


if __name__ == "__main__":
    main()
