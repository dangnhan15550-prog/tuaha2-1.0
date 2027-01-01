#!/usr/bin/env python3
"""Build a clean, balanced token stream for the final low-LR annealing phase
of tuaha2 1.0's from-scratch training (curated Vietnamese Q&A + lessons +
short clean Wikipedia paragraphs)."""
import json
import random
from array import array
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "model" / "tokenizer" / "tokenizer.json"
CORPUS = ROOT / "work" / "corpus" / "vi_clean.txt"
OUT = ROOT / "work" / "anneal_tokens.bin"


def main():
    tok = Tokenizer.from_file(str(TOK))
    bos, eos, user, ass = (tok.token_to_id(f"<|{x}|>") for x in ("bos", "eos", "user", "assistant"))
    rng = random.Random(20270102)
    stream = array("I")

    qa = [json.loads(l) for l in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    docs = [f"<|user|>{r['q'].strip()}<|assistant|>{r['a'].strip()}<|eos|>" for r in qa]
    for lang, lessons in courses.items():
        name = lang.upper() if lang in ("cpp", "csharp") else lang.capitalize()
        for l in lessons:
            parts = []
            for k in ("summary", "code", "output", "tip", "exercise"):
                if l.get(k):
                    parts.append(l[k].strip() if k != "code" else "```" + lang + "\n" + l["code"].strip() + "\n```")
            ans = "\n\n".join(parts)
            q = f"Giải thích bài '{l['title']}' trong {name} và cho ví dụ."
            docs.append(f"<|user|>{q}<|assistant|>{ans}<|eos|>")

    for rep in range(60):
        rng.shuffle(docs)
        for d in docs:
            s = d.split("<|user|>")[1].split("<|assistant|>")
            q_ids = tok.encode(s[0], add_special_tokens=False).ids
            a_ids = tok.encode(s[1].replace("<|eos|>", ""), add_special_tokens=False).ids
            stream.extend([bos, user] + q_ids + [ass] + a_ids + [eos])

    # 30% clean short Wikipedia paragraphs mixed in to avoid overfitting
    lines = []
    with CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if 150 < len(s) < 1200 and rng.random() < 0.04:
                lines.append(s)
    rng.shuffle(lines)
    n_wiki = int(len(stream) * 0.45)
    acc = 0
    for line in lines:
        if acc >= n_wiki:
            break
        ids = tok.encode(line, add_special_tokens=False).ids[:350]
        stream.extend([bos] + ids + [eos])
        acc += len(ids)

    with OUT.open("wb") as f:
        f.write(stream.tobytes())
    print(f"Anneal stream: {len(stream):,} tokens ({OUT.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
