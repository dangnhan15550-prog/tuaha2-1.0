#!/usr/bin/env python3
"""Tokenize the Vietnamese corpus with our from-scratch BPE into a compact uint32 stream.

Packs Wikipedia documents and oversampled curated Q&A / programming lessons
into one continuous token stream with explicit <|eos|> boundaries.
"""
import argparse
import json
import random
from array import array
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "model" / "tokenizer" / "tokenizer.json"
CORPUS = ROOT / "work" / "corpus" / "vi_clean.txt"
OUT = ROOT / "work" / "tokens.bin"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=14_000_000)
    ap.add_argument("--qa-repeat", type=int, default=40)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK))
    eos = tok.token_to_id("<|eos|>")
    bos = tok.token_to_id("<|bos|>")
    user = tok.token_to_id("<|user|>")
    assistant = tok.token_to_id("<|assistant|>")
    assert None not in (eos, bos, user, assistant)

    rng = random.Random(20270101)
    stream = array("I")
    cur = 0

    def add_ids(ids):
        nonlocal cur
        stream.extend(ids)
        cur += len(ids)

    # 1) Curated identity Q&A in chat format, oversampled
    qa = [json.loads(l) for l in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    qa_docs = []
    for r in qa:
        qa_docs.append(f"<|user|>{r['q'].strip()}<|assistant|>{r['a'].strip()}<|eos|>")
    for lang, lessons in courses.items():
        name = lang.upper() if lang in ("cpp", "csharp") else lang.capitalize()
        for l in lessons:
            parts = [f"Giải thích bài '{l['title']}' trong {name}." ]
            if l.get("summary"): parts.append(l["summary"])
            if l.get("code"): parts.append("```" + lang + "\n" + l["code"] + "\n```")
            if l.get("output"): parts.append("Kết quả: " + l["output"])
            if l.get("tip"): parts.append("Lưu ý: " + l["tip"])
            qa_docs.append("<|user|>" + "\n\n".join(parts) + "<|assistant|>" + "\n\n".join(parts[1:]) + "<|eos|>")

    for rep in range(args.qa_repeat):
        rng.shuffle(qa_docs)
        for d in qa_docs:
            # inject special tokens explicitly by encoding segments
            segs = d.split("<|user|>")[1].split("<|assistant|>")
            q_ids = tok.encode(segs[0], add_special_tokens=False).ids
            a_ids = tok.encode(segs[1].replace("<|eos|>", ""), add_special_tokens=False).ids
            add_ids([bos, user] + q_ids + [assistant] + a_ids + [eos])
        if rep % 10 == 0:
            print(f"QA pass {rep}/{args.qa_repeat}: {cur/1e6:.2f}M tokens", flush=True)

    # 2) Wikipedia text, shuffled articles streamed from disk
    lines = []
    with CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if len(s) > 120:
                lines.append(s)
    rng.shuffle(lines)
    buf = []
    for line in lines:
        buf.append(line)
        if len(buf) >= 128:
            enc = tok.encode("\n\n".join(buf), add_special_tokens=False).ids
            for start in range(0, len(enc), 900):
                add_ids([bos] + enc[start:start + 900] + [eos])
                if cur >= args.max_tokens:
                    break
            buf = []
            if cur >= args.max_tokens:
                break
        if cur >= args.max_tokens:
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        f.write(stream.tobytes())
    meta = {"tokens": cur, "vocab_size": tok.get_vocab_size(with_added_tokens=True),
            "special": {"pad": 0, "bos": bos, "eos": eos, "unk": tok.token_to_id("<|unk|>"),
                        "user": user, "assistant": assistant}}
    (ROOT / "work" / "data_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {cur:,} tokens ({OUT.stat().st_size/1e6:.1f} MB) to {OUT}", flush=True)


if __name__ == "__main__":
    main()
