#!/usr/bin/env python3
"""Build a short-prompt / instruction-following polish stream for tuaha2 1.0.

Targets observed weaknesses: short slang greetings ("ê", "mày ơi"), explicit
code-writing requests, off-topic questions, and repetitive rambling.
"""
import json
import random
from array import array
from pathlib import Path
from tokenizers import Tokenizer

from prepare_data import arithmetic_docs

ROOT = Path(__file__).resolve().parent.parent
TOK = ROOT / "model" / "tokenizer" / "tokenizer.json"
CHAT = ROOT / "work" / "vi_chatalpaca_cleaned.json"
OUT = ROOT / "work" / "polish_tokens.bin"


def main():
    tok = Tokenizer.from_file(str(TOK))
    bos, eos, user, ass = (tok.token_to_id(f"<|{x}|>") for x in ("bos", "eos", "user", "assistant"))
    rng = random.Random(20270106)
    pairs = []

    guards = [json.loads(l) for l in (ROOT / "data" / "chat_guards.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for _ in range(30):
        pairs.extend((r["q"], r["a"]) for r in guards)

    identity = [json.loads(l) for l in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for _ in range(8):
        pairs.extend((r["q"], r["a"]) for r in identity)

    # Code-writing instructions built from the 200 lessons (varied phrasings)
    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    for lang, lessons in courses.items():
        name = lang.upper() if lang in ("cpp", "csharp") else lang.capitalize()
        for l in lessons:
            code = l.get("code", "").strip()
            if not code:
                continue
            q = rng.choice([
                f"Viết code {name} cho bài '{l['title']}'.",
                f"Cho mình ví dụ code {name} về {l['title']}.",
                f"Hãy viết đoạn code {name}minh họa: {l['title']}.",
            ])
            a = "```" + lang + "\n" + code + "\n```"
            if l.get("summary"):
                a = l["summary"].strip() + "\n\n" + a
            if l.get("tip"):
                a += "\n\nLưu ý: " + l["tip"].strip()
            pairs.append((q, a))

    # Short, natural single-turn Vietnamese chat
    if CHAT.exists():
        chat = json.loads(CHAT.read_text(encoding="utf-8"))
        rng.shuffle(chat)
        for row in chat[:12000]:
            conv = row.get("conversations", [])
            for i in range(0, len(conv) - 1, 2):
                h, g = conv[i].get("value", "").strip(), conv[i + 1].get("value", "").strip()
                if 2 < len(h) < 500 and 5 < len(g) < 900:
                    pairs.append((h, g))
                    break

    for q, a in arithmetic_docs(rng, 4000):
        pairs.append((q, a))

    rng.shuffle(pairs)
    stream = array("I")
    for q, a in pairs:
        ids = ([bos, user] + tok.encode(q, add_special_tokens=False).ids
               + [ass] + tok.encode(a, add_special_tokens=False).ids[:800] + [eos])
        stream.extend(ids)
    OUT.write_bytes(stream.tobytes())
    print(f"Polish stream: {len(pairs):,} pairs, {len(stream):,} tokens")


if __name__ == "__main__":
    main()
