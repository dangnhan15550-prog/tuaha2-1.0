#!/usr/bin/env python3
"""Train tuaha2 1.0 from random init on the from-scratch Vietnamese token stream."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tuaha2_model import Config, Tuaha2LM
TOKENS = ROOT / "work" / "tokens.bin"
MODEL_DIR = ROOT / "model"


def get_batch(data, B, T, rng):
    max_start = len(data) - T - 1
    starts = rng.integers(0, max_start, size=B)
    xs = np.stack([data[s:s + T] for s in starts])
    ys = np.stack([data[s + 1:s + T + 1] for s in starts])
    return (torch.from_numpy(xs.astype(np.int64)),
            torch.from_numpy(ys.astype(np.int64)))


@torch.no_grad()
def eval_loss(model, data, B, T, batches=12):
    model.eval()
    rng = np.random.default_rng(777)
    total = 0.0
    for _ in range(batches):
        x, y = get_batch(data, B, T, rng)
        logits = model(x)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).item()
    model.train()
    return total / batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=8_000_000)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(20270101)
    rng = np.random.default_rng(20270101)

    data = np.memmap(TOKENS, dtype=np.uint32, mode="r")
    print(f"Token stream: {len(data):,} tokens", flush=True)
    val_cut = int(len(data) * 0.98)
    train_data = data[:val_cut]
    val_data = data[val_cut:]

    cfg = Config(n_layer=6, n_embd=384, n_head=8, n_inner=1024, max_seq_len=512)
    model = Tuaha2LM(cfg)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print("Resumed from", args.resume, flush=True)
    print(f"tuaha2 1.0 from-scratch | {model.num_params():,} parameters", flush=True)

    tokens_per_micro = args.batch_size * args.seq_len
    total_micro = args.max_tokens // tokens_per_micro
    total_steps = max(1, total_micro // args.grad_accum)
    print(f"Budget {args.max_tokens/1e6:.1f}M tokens | {total_steps} optimizer steps", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        p = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * min(1.0, p)))

    model.train()
    t0 = time.time()
    step, micro, seen = 0, 0, 0
    running = 0.0
    history = []
    opt.zero_grad(set_to_none=True)
    while step < total_steps:
        x, y = get_batch(train_data, args.batch_size, args.seq_len, rng)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        (loss / args.grad_accum).backward()
        running += loss.item()
        micro += 1
        seen += tokens_per_micro
        if micro % args.grad_accum == 0:
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                avg = running / max(1, micro)
                elapsed = time.time() - t0
                print(f"step {step}/{total_steps} | loss {avg:.4f} | lr {lr:.2e} | "
                      f"{seen/1e6:.2f}M tok | {seen/elapsed:.0f} tok/s | {elapsed/60:.1f} min", flush=True)
                history.append({"step": step, "loss": round(avg, 4), "tokens": seen})
                running, micro = 0.0, 0
            if args.save_every and step % args.save_every == 0:
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step, "tokens": seen},
                           ROOT / "work" / "checkpoint.pt")

    val = eval_loss(model, val_data, args.batch_size, args.seq_len)
    elapsed = time.time() - t0
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "step": step, "tokens": seen, "val_loss": val},
               MODEL_DIR / "tuaha2-1.0.pt")
    (MODEL_DIR / "config.json").write_text(json.dumps(cfg.__dict__, indent=2), encoding="utf-8")
    report = {
        "model": "tuaha2 1.0",
        "training": "from scratch (random initialization, no pretrained weights or fine-tuning)",
        "architecture": "decoder-only Transformer: RoPE, Pre-LN, causal GELU MLP, tied embeddings",
        "parameters": model.num_params(),
        "vocab_size": cfg.vocab_size,
        "context_length": cfg.max_seq_len,
        "train_tokens": seen,
        "optimizer": "AdamW beta=(0.9,0.95) wd=0.1, cosine decay, grad clip 1.0",
        "peak_lr": args.lr,
        "min_lr": args.min_lr,
        "effective_batch_tokens": tokens_per_micro * args.grad_accum,
        "steps": step,
        "elapsed_minutes": round(elapsed / 60, 2),
        "tokens_per_second": round(seen / elapsed),
        "final_val_loss": round(val, 4),
        "loss_history": history,
        "corpora": [
            "Vietnamese Wikipedia plaintext (ffatty/plaintext-wikipedia-full-vietnamese, CC BY-SA 4.0)",
            "200 programming lessons (10 languages) + 47 curated Vietnamese Q&A",
        ],
    }
    (ROOT / "data" / "training_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE | val_loss {val:.4f} | {elapsed/60:.1f} min | saved model/tuaha2-1.0.pt", flush=True)


if __name__ == "__main__":
    main()
