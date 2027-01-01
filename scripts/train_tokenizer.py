#!/usr/bin/env python3
"""Train a Vietnamese byte-level BPE tokenizer from scratch for tuaha2 1.0.

No pretrained vocabulary is used: the alphabet, merges and token frequencies
are learned exclusively from the local Vietnamese corpus (Wikipedia vi +
curated lessons & identity Q&A).
"""
import json
import random
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "work" / "corpus" / "vi_clean.txt"
OUT = ROOT / "model" / "tokenizer"
VOCAB_SIZE = 8192
SAMPLE_CHARS = 8_000_000  # ~8M chars is ample for an 8k BPE vocabulary under 2 GB RAM


def iter_texts():
    # Curated Vietnamese Q&A and programming lessons, weighted by repetition
    for _ in range(12):
        for line in (ROOT / "data" / "identity.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                yield r["q"] + "\n" + r["a"]
    courses = json.loads((ROOT / "data" / "courses.json").read_text(encoding="utf-8"))
    for _ in range(3):
        for lessons in courses.values():
            for lesson in lessons:
                yield "\n".join(str(lesson.get(k, "")) for k in
                                ("title", "summary", "code", "output", "tip", "exercise"))

    # Stream Wikipedia article bodies (no full-corpus allocation)
    rng = random.Random(20270101)
    with CORPUS.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if len(line) > 120 and rng.random() < 0.25:
                yield line


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    special = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>", "<|user|>", "<|assistant|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    buf, total = [], 0
    for s in iter_texts():
        buf.append(s)
        total += len(s)
        if total >= SAMPLE_CHARS:
            break
    print(f"Training BPE on {len(buf)} texts, {total/1e6:.1f}M chars ...", flush=True)
    tok.train_from_iterator(iter(buf), trainer=trainer)
    tok.save(str(OUT / "tokenizer.json"))
    print("Vocab size:", tok.get_vocab_size(with_added_tokens=True))
    ids = tok.encode("Xin chào, mình là tuaha2 1.0 — mô hình AI tiếng Việt.").ids
    print("Encoded:", len(ids), "tokens ->", tok.decode(ids))


if __name__ == "__main__":
    main()
