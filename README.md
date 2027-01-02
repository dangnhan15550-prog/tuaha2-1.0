# tuaha2 1.0

> **A Vietnamese language model built from scratch — runs 100% offline.**
> The `2` in **tuaha2 1.0** is a permanent part of the name.

`tuaha2 1.0` is **not a fine-tune** and loads **no pretrained weights**. Every component was created in this repository:

| Component | How it was built |
|---|---|
| Tokenizer | Byte-level BPE **trained from scratch** on 8M Vietnamese characters (8,192 tokens) |
| Architecture | Decoder-only Transformer **written from scratch** in `tuaha2_model.py`: RoPE, Pre-LN, causal self-attention, GELU MLP, tied embeddings |
| Weights | **Randomly initialized** (`N(0, 0.02)`) and trained end-to-end with AdamW |
| Training data | ~21.1M tokens: Vietnamese Wikipedia (53.5%), Vietnamese chat (35.6%), arithmetic (9.3%), programming lessons (1.1%), curated Q&A (0.5%) |
| Local tools | `web/calc.js` (exact arithmetic), `web/guard.js` (short/slang prompts, loop truncation), `web/code_snippets.js` (retrieval of 200 built-in code examples) — all labeled as local tools, not model output |
| Deployment | Dynamic INT8 ONNX (~12 MB) + locally vendored ONNX Runtime Web — **no CDN, no API calls** |

**Specs:** 11,413,248 parameters · 6 layers · 8 attention heads · embedding dim 384 · context 256 tokens · 8,192-token vocabulary.

**Hugging Face model:** [dangnhan15550/tuaha2-1.0](https://huggingface.co/dangnhan15550/tuaha2-1.0)

---

## Demo chat

A real offline conversation with **tuaha2 1.0** in the browser (screenshot from `screenshots/demo-chat-v4.png`):

![tuaha2 1.0 demo chat](screenshots/demo-chat-v4.png)

---

## Run locally

### Option 1 — Web UI (offline in your browser)

```bash
cd web
python3 -m http.server 8080
```

Open [http://localhost:8080](http://localhost:8080) and click **"Nạp tuaha2 1.0"** (Load model). Once loaded, you can disconnect from the Internet and keep chatting — inference runs entirely on your device via WebAssembly.

> A local static server is required only because browsers block `fetch()` on `file://` URLs. No data is sent anywhere.

### Option 2 — Terminal (Python CLI)

```bash
python3 -m pip install -r requirements.txt
python3 scripts/generate.py "Bạn là ai?"
python3 scripts/generate.py --chat                     # interactive conversation
python3 scripts/generate.py --greedy "Python là gì?"   # deterministic output
```

Useful flags: `--max-new-tokens 80`, `--temperature 0.5`, `--top-k 40`, `--top-p 0.92`, `--threads 2`.

### Option 3 — Import in your own Python code

```python
import sys
sys.path.insert(0, ".")
from scripts.generate import load, reply

model, tok = load()
print(reply(model, tok, [], "Xin chào!", type("Args", (), {
    "max_new_tokens": 60, "context": 256, "temperature": 0.5,
    "top_k": 40, "top_p": 0.92, "greedy": False,
})()))
```

---

## Train it yourself from scratch

Requires Python 3.10+ and ~2 GB RAM (CPU-only works; GPU accelerates via PyTorch automatically if available).

```bash
python3 -m pip install -r requirements.txt

# 1. Download & clean Vietnamese Wikipedia plaintext into work/corpus/vi_clean.txt
python3 scripts/fetch_corpus.py

# 2. Train the byte-level BPE tokenizer from scratch
python3 scripts/train_tokenizer.py

# 3. Tokenize the corpus into a uint32 token stream
python3 scripts/prepare_data.py --max-tokens 14000000 --qa-repeat 40

# 4. Train the Transformer from random initialization
python3 scripts/train.py --max-tokens 10000000 --batch-size 2 --grad-accum 4

# 5. Low-LR annealing on the clean balanced stream (still the same from-scratch model)
python3 scripts/prepare_anneal.py
python3 scripts/anneal.py --max-tokens 1200000

# 6. Export INT8 ONNX for the offline web UI
python3 scripts/export_onnx.py

# 7. Try it locally
python3 scripts/generate.py --chat
```

Actual training metrics are in `data/training_report.json`: loss 9.05 → ~2.96 over 20M main tokens (val_loss **2.94**), plus ~1.09M low-LR annealing/polish tokens — 21,086,208 tokens total, ~188 minutes on 2 CPU cores.

The chat corpus is [`5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca`](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca) (Apache-2.0). Coding lessons are intentionally down-weighted to ~1.1% of the main stream after v1 tended to emit code on unrelated prompts.

---

## Project layout

```
tuaha2_model.py                 Transformer written from scratch (PyTorch)
model/
  config.json                   Architecture config
  tuaha2-1.0.pt                 Trained PyTorch weights
  tokenizer/tokenizer.json      From-scratch BPE tokenizer
web/
  index.html, app.js, tokenizer.js   Offline chat UI + browser inference
  vendor/                       ONNX Runtime Web (local, MIT)
  model/tuaha2-1.0-int8.onnx    Quantized model (~12 MB)
scripts/
  fetch_corpus.py               Download & clean Vietnamese Wikipedia
  train_tokenizer.py            Train BPE from scratch
  prepare_data.py               Build training token stream
  train.py                      Main from-scratch training loop
  prepare_anneal.py, anneal.py  Low-LR annealing phase
  export_onnx.py                ONNX + dynamic INT8 export
  generate.py                   Local terminal CLI
web/calc.js                     Deterministic offline arithmetic evaluator
web/guard.js                    Short-prompt replies + repetition-loop truncation
web/code_snippets.js            Local retrieval over 200 lesson code examples
scripts/prepare_polish.py       Build instruction/short-prompt polish stream
data/
  identity.jsonl                50 curated Vietnamese Q&A
  courses.json                  200 programming lessons (10 languages)
  training_report.json          Full training metrics
```

## Local guardrails (why some replies are labeled)

A from-scratch 11.4M-parameter model cannot reliably handle short slang prompts (`ê`, `mày ơi`), exact arithmetic, or open-ended code requests. The web UI therefore uses **transparent, deterministic local tools** and labels every such reply:
- `web/calc.js` — parses numeric expressions and returns exact results.
- `web/guard.js` — answers short greetings/identity questions from curated local replies and truncates repetition loops in model output.
- `web/code_snippets.js` — retrieves the matching example from the 200 built-in programming lessons when a user asks for code; vague code requests get a clarifying question.

These rules run offline and are clearly marked as local tools — the neural model itself remains 11,413,248 parameters trained from scratch.

## Known limitations

This is a **small (11.4M-parameter) model trained from scratch on a CPU** — roughly 1,000× less training data than modern chat models:
- On open-ended or factual questions outside the tools/corpus it **often repeats phrases or falls back to memorized snippets**.
- It **cannot do arithmetic or multi-step reasoning on its own**; exact results come from `web/calc.js`.
- It cannot compose complete programs or self-test code; code answers come from the local retrieval library. Its architecture and training loop were written by humans; only the weights are learned from data.
- No up-to-date knowledge. Always verify important answers.
- To make it genuinely stronger, scale up `n_layer`/`n_embd` and train on hundreds of millions to billions of tokens on a GPU — the same code supports it.

## Data sources & licenses

- **Vietnamese Wikipedia** via [`ffatty/plaintext-wikipedia-full-vietnamese`](https://huggingface.co/datasets/ffatty/plaintext-wikipedia-full-vietnamese) (derived from Wikimedia Foundation dumps), licensed under **CC BY-SA 4.0**. Share-alike attribution applies to redistributions and derivative works.
- `data/courses.json`: 200 Vietnamese programming lessons (10 languages × 20 lessons).
- `data/identity.jsonl`: 50 curated identity/general Q&A pairs authored for this project.
- `web/vendor/`: ONNX Runtime Web © Microsoft Corporation, MIT License.

---
**tuaha2 1.0** — written from scratch, trained from scratch, runs offline.
