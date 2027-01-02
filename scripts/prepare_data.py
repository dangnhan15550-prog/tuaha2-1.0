#!/usr/bin/env python3
"""Build the balanced Vietnamese training stream for tuaha2 1.0 (from scratch).

Sources (all tokenized with our from-scratch BPE, document-level shuffled):
  * Vietnamese Wikipedia plaintext (general language knowledge)
  * Vietnamese multi-turn chat (5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca, Apache-2.0)
  * 200 programming lessons (down-weighted to avoid code hallucination)
  * 50 curated identity Q&A
  * Procedurally generated Vietnamese arithmetic examples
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
CHAT = ROOT / "work" / "vi_chatalpaca_cleaned.json"
OUT = ROOT / "work" / "tokens.bin"


def arithmetic_docs(rng, n=30000):
    docs = []
    ops = ["+", "-", "×", ":"]
    for _ in range(n):
        a, b = rng.randint(2, 999), rng.randint(2, 99)
        op = rng.choice(ops)
        if op == "+":
            ans, expr = a + b, f"{a} + {b}"
        elif op == "-":
            a = max(a, b + 1)
            ans, expr = a - b, f"{a} - {b}"
        elif op == "×":
            a = rng.randint(2, 99); b = rng.randint(2, 49)
            ans, expr = a * b, f"{a} × {b}"
        else:
            ans = rng.randint(2, 99); expr = f"{ans * b} : {b}"
        q = rng.choice([
            f"Tính {expr} bằng bao nhiêu?",
            f"{expr} có kết quả là gì?",
            f"Hãy tính giá trị của biểu thức {expr}.",
        ])
        a_txt = rng.choice([f"{expr} = {ans}.", f"Kết quả của {expr} là {ans}.", f"{expr} bằng {ans}."])
        docs.append((q, a_txt))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=14_000_000)
    ap.add_argument("--qa-repeat", type=int, default=12, help="identity Q&A repeats")
    ap.add_argument("--lesson-repeat", type=int, default=2, help="coding lesson repeats")
    ap.add_argument("--chat-limit", type=int, default=12697)
    ap.add_argument("--chat-repeat", type=int, default=2)
    ap.add_argument("--arith", type=int, default=30000)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(TOK))
    bos, eos, user, ass = (tok.token_to_id(f"<|{x}|>") for x in ("bos", "eos", "user", "assistant"))
    rng = random.Random(20270101)

    # Build a list of (kind, text-or-(q,a)) documents, then shuffle at document level
    docs = []

    identity = [json.loads(l) for l in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for _ in range(args.qa_repeat):
        for r in identity:
            docs.append(("qa", (r["q"].strip(), r["a"].strip())))

    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    lessons = []
    for lang, items in courses.items():
        name = lang.upper() if lang in ("cpp", "csharp") else lang.capitalize()
        for l in items:
            parts = [l.get("summary", "").strip()]
            if l.get("code"):
                parts.append("```" + lang + "\n" + l["code"].strip() + "\n```")
            if l.get("output"):
                parts.append("Kết quả: " + l["output"].strip())
            if l.get("tip"):
                parts.append("Lưu ý: " + l["tip"].strip())
            ans = "\n\n".join(p for p in parts if p)
            lessons.append((f"Giải thích bài '{l['title']}' trong {name} và cho ví dụ.", ans))
    for _ in range(args.lesson_repeat):
        for q, a in lessons:
            docs.append(("lesson", (q, a)))

    for q, a in arithmetic_docs(rng, args.arith):
        docs.append(("arith", (q, a)))

    # Vietnamese multi-turn chat -> single-turn pairs (with occasional previous turn)
    if CHAT.exists():
        chat = json.loads(CHAT.read_text(encoding="utf-8"))
        base_chat = []
        for row in chat[:args.chat_limit]:
            conv = row.get("conversations", [])
            prev = ""
            for i in range(0, len(conv) - 1, 2):
                h = conv[i].get("value", "").strip()
                g = conv[i + 1].get("value", "").strip()
                if not h or not g or len(h) > 1200 or len(g) > 1800:
                    continue
                q = (prev + "\n" + h) if (prev and rng.random() < 0.2) else h
                base_chat.append(("chat", (q, g)))
                prev = h
        for _ in range(args.chat_repeat):
            docs.extend(base_chat)

    # Wikipedia plain documents
    wiki_lines = []
    with CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if len(s) > 150:
                wiki_lines.append(s)
    rng.shuffle(wiki_lines)
    for line in wiki_lines:
        docs.append(("wiki", line))

    # Keep 100% of the core curated data (identity, lessons, arithmetic),
    # then fill the remaining budget with ~40% chat / ~60% Wikipedia.
    core = [d for d in docs if d[0] in ("qa", "lesson", "arith")]
    chat_docs = [d for d in docs if d[0] == "chat"]
    wiki_docs = [d for d in docs if d[0] == "wiki"]
    rng.shuffle(chat_docs)
    rng.shuffle(wiki_docs)

    def encode_doc(item):
        if isinstance(item, tuple):
            q, a = item
            return ([bos, user] + tok.encode(q, add_special_tokens=False).ids
                    + [ass] + tok.encode(a, add_special_tokens=False).ids[:900] + [eos])
        return [bos] + tok.encode(item, add_special_tokens=False).ids[:700] + [eos]

    stream = array("I")
    counts = {}
    for kind, item in core:
        ids = encode_doc(item)
        stream.extend(ids)
        counts[kind] = counts.get(kind, 0) + len(ids)

    # Select ~40% chat / ~60% Wikipedia to fill the remaining budget, then shuffle all
    remaining = args.max_tokens - len(stream)
    target_chat = int(remaining * 0.40)
    chosen = list(core)
    c_tok = w_tok = 0
    ci = wi = 0
    while (c_tok < target_chat or w_tok < remaining - target_chat) and (ci < len(chat_docs) or wi < len(wiki_docs)):
        if c_tok < target_chat and ci < len(chat_docs):
            n = len(encode_doc(chat_docs[ci][1])); chosen.append(chat_docs[ci]); c_tok += n; ci += 1
        if w_tok < remaining - target_chat and wi < len(wiki_docs):
            n = len(encode_doc(wiki_docs[wi][1])); chosen.append(wiki_docs[wi]); w_tok += n; wi += 1
    rng.shuffle(chosen)

    for kind, item in chosen:
        ids = encode_doc(item)
        if len(stream) + len(ids) > args.max_tokens:
            continue
        stream.extend(ids)
        counts[kind] = counts.get(kind, 0) + len(ids)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("wb") as f:
        f.write(stream.tobytes())
    meta = {"tokens": len(stream), "vocab_size": tok.get_vocab_size(with_added_tokens=True),
            "token_share_by_source": {k: round(v / len(stream), 3) for k, v in counts.items()}}
    (ROOT / "work" / "data_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(stream):,} tokens ({OUT.stat().st_size/1e6:.1f} MB)")
    print("Token share:", meta["token_share_by_source"])


if __name__ == "__main__":
    main()
