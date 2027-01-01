#!/usr/bin/env python3
"""Run tuaha2 1.0 locally from the terminal (single prompt or interactive chat).

Examples:
  python3 scripts/generate.py "Bạn là ai?"
  python3 scripts/generate.py --chat
  python3 scripts/generate.py --greedy --max-new-tokens 60 "Python là gì?"
"""
import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tuaha2_model import Config, Tuaha2LM

MODEL = ROOT / "model" / "tuaha2-1.0.pt"
TOK = ROOT / "model" / "tokenizer" / "tokenizer.json"


def load():
    ck = torch.load(MODEL, map_location="cpu", weights_only=False)
    model = Tuaha2LM(Config(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    tok = Tokenizer.from_file(str(TOK))
    return model, tok


def build_ids(tok, history, prompt, max_ctx=256, max_new=80):
    bos, eos, user, ass = (tok.token_to_id(f"<|{s}|>") for s in ("bos", "eos", "user", "assistant"))
    ids = [bos]
    for q, a in history[-3:]:
        ids += [user] + tok.encode(q, add_special_tokens=False).ids + [ass]
        ids += tok.encode(a, add_special_tokens=False).ids + [eos]
    ids += [user] + tok.encode(prompt, add_special_tokens=False).ids + [ass]
    if len(ids) > max_ctx - max_new:
        ids = ids[-(max_ctx - max_new):]
    return ids, {eos, user, bos}


def reply(model, tok, history, prompt, args):
    ids, stop_ids = build_ids(tok, history, prompt, args.context, args.max_new_tokens)
    with torch.no_grad():
        out = model.generate(
            torch.tensor([ids]), max_new_tokens=args.max_new_tokens,
            temperature=0.0 if args.greedy else args.temperature,
            top_k=args.top_k, top_p=args.top_p,
            stop_ids=stop_ids, use_cache=True,
        )[0].tolist()
    text = tok.decode(out[len(ids):], skip_special_tokens=True).strip()
    return text or "(no text generated)"


def main():
    ap = argparse.ArgumentParser(description="tuaha2 1.0 local inference CLI")
    ap.add_argument("prompt", nargs="?", help="single prompt to answer")
    ap.add_argument("--chat", action="store_true", help="interactive conversation")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    print("Loading tuaha2 1.0 (from-scratch Vietnamese model)...", flush=True)
    model, tok = load()
    print("Ready. 11,413,248 parameters | offline | CPU\n", flush=True)

    if args.chat:
        history = []
        print("Type your question in Vietnamese. Blank line or Ctrl+D to exit.\n")
        while True:
            try:
                prompt = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            ans = reply(model, tok, history, prompt, args)
            print("tuaha2 1.0:", ans, "\n", flush=True)
            history.append((prompt, ans))
        return

    if not args.prompt:
        ap.print_help()
        return
    print("tuaha2 1.0:", reply(model, tok, [], args.prompt, args))


if __name__ == "__main__":
    main()
