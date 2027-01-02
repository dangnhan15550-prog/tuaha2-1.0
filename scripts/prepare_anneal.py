#!/usr/bin/env python3
"""Build a clean, balanced stream for the low-LR annealing phase of tuaha2 1.0.

Mix: Vietnamese multi-turn chat (~55%), curated identity (~15%),
procedural arithmetic (~15%), programming lessons (~8%), short Wikipedia (~7%).
"""
import json
import random
from array import array
from pathlib import Path
from tokenizers import Tokenizer

from prepare_data import arithmetic_docs

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "model" / "tokenizer" / "tokenizer.json"
CORPUS = ROOT / "work" / "corpus" / "vi_clean.txt"
CHAT = ROOT / "work" / "vi_chatalpaca_cleaned.json"
OUT = ROOT / "work" / "anneal_tokens.bin"


def main():
    tok = Tokenizer.from_file(str(TOK))
    bos, eos, user, ass = (tok.token_to_id(f"<|{x}|>") for x in ("bos", "eos", "user", "assistant"))
    rng = random.Random(20270102)
    docs = []

    identity = [json.loads(l) for l in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for _ in range(25):
        for r in identity:
            docs.append(("qa", (r["q"].strip(), r["a"].strip())))

    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    for lang, items in courses.items():
        name = lang.upper() if lang in ("cpp", "csharp") else lang.capitalize()
        for l in items:
            parts = [l.get("summary", "").strip()]
            if l.get("code"): parts.append("```" + lang + "\n" + l["code"].strip() + "\n```")
            if l.get("tip"): parts.append("Lưu ý: " + l["tip"].strip())
            docs.append(("lesson", (f"Giải thích bài '{l['title']}' trong {name}.", "\n\n".join(p for p in parts if p))))
    for q, a in arithmetic_docs(rng, 8000):
        docs.append(("arith", (q, a)))

    if CHAT.exists():
        chat = json.loads(CHAT.read_text(encoding="utf-8"))
        rng.shuffle(chat)
        for row in chat[:6000]:
            conv = row.get("conversations", [])
            for i in range(0, len(conv) - 1, 2):
                h = conv[i].get("value", "").strip()
                g = conv[i + 1].get("value", "").strip()
                if h and g and len(h) < 1200 and len(g) < 1800:
                    docs.append(("chat", (h, g)))
                    break  # 1 turn per conversation for diversity

    lines = []
    with CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if 150 < len(s) < 1200 and rng.random() < 0.03:
                lines.append(s)
    rng.shuffle(lines)
    for line in lines[:3000]:
        docs.append(("wiki", line))

    rng.shuffle(docs)
    stream = array("I")
    counts = {}
    for kind, item in docs:
        if isinstance(item, tuple):
            q, a = item
            ids = ([bos, user] + tok.encode(q, add_special_tokens=False).ids
                   + [ass] + tok.encode(a, add_special_tokens=False).ids[:900] + [eos])
        else:
            ids = [bos] + tok.encode(item, add_special_tokens=False).ids[:700] + [eos]
        stream.extend(ids)
        counts[kind] = counts.get(kind, 0) + len(ids)
    with OUT.open("wb") as f:
        f.write(stream.tobytes())
    print(f"Anneal stream: {len(stream):,} tokens | share:",
          {k: round(v / len(stream), 3) for k, v in counts.items()})


if __name__ == "__main__":
    main()
