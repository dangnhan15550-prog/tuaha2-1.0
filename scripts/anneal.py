#!/usr/bin/env python3
"""Low-learning-rate annealing phase of tuaha2 1.0's from-scratch training.

Continues training the model produced by scripts/train.py on a clean, balanced
Vietnamese stream with cosine decay to near-zero LR. Not a fine-tune of any
external model — same architecture, same weights, same from-scratch run.
"""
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

TOKENS = ROOT / "work" / "anneal_tokens.bin"
DEFAULT_TOKENS = TOKENS
CKPT = ROOT / "model" / "tuaha2-1.0.pt"


def get_batch(data, B, T, rng):
    starts = rng.integers(0, len(data) - T - 1, size=B)
    xs = np.stack([data[s:s + T] for s in starts])
    ys = np.stack([data[s + 1:s + T + 1] for s in starts])
    return torch.from_numpy(xs.astype(np.int64)), torch.from_numpy(ys.astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=1_200_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--stream", default=str(DEFAULT_TOKENS))
    args = ap.parse_args()

    torch.set_num_threads(2)
    rng = np.random.default_rng(20270103)
    data = np.memmap(args.stream, dtype=np.uint32, mode="r")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])
    model = Tuaha2LM(cfg)
    model.load_state_dict(ck["model"])
    model.train()
    print(f"Annealing from-scratch model | {model.num_params():,} params | {len(data):,} clean tokens", flush=True)

    tot_micro = args.max_tokens // (args.batch_size * args.seq_len)
    tot_steps = max(1, tot_micro // args.grad_accum)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    t0, step, micro, seen, running = time.time(), 0, 0, 0, 0.0
    opt.zero_grad(set_to_none=True)
    while step < tot_steps:
        x, y = get_batch(data, args.batch_size, args.seq_len, rng)
        loss = F.cross_entropy(model(x).reshape(-1, cfg.vocab_size), y.reshape(-1))
        (loss / args.grad_accum).backward()
        running += loss.item()
        micro += 1
        seen += args.batch_size * args.seq_len
        if micro % args.grad_accum == 0:
            p = step / max(1, tot_steps - 1)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * p))
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0 or step == 1:
                print(f"anneal {step}/{tot_steps} | loss {running/max(1,micro):.4f} | lr {lr:.2e} | "
                      f"{seen/1e6:.2f}M tok | {(time.time()-t0)/60:.1f} min", flush=True)
                running, micro = 0.0, 0

    elapsed = time.time() - t0
    ck["model"] = model.state_dict()
    ck["tokens"] = ck.get("tokens", 0) + seen
    ck["anneal_tokens"] = seen
    ck["anneal_minutes"] = round(elapsed / 60, 2)
    torch.save(ck, CKPT)
    report_path = ROOT / "data" / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    report["annealing"] = {"tokens": seen, "lr": args.lr, "cosine_to_zero": True,
                           "elapsed_minutes": round(elapsed / 60, 2)}
    report["total_training_tokens"] = ck["tokens"]
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ANNEAL DONE in {elapsed/60:.1f} min | total tokens {ck['tokens']:,}", flush=True)


if __name__ == "__main__":
    main()
