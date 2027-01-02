---
language: vi
license: cc-by-sa-4.0
tags:
- vietnamese
- language-model
- transformer
- from-scratch
- onnx
- offline
- rotatory-positional-embedding
---

# tuaha2 1.0

**A Vietnamese language model built completely from scratch — runs 100% offline.**
The `2` in **tuaha2 1.0** is a permanent part of the name.

No pretrained weights, no fine-tuning: the Transformer architecture is written from scratch (`tuaha2_model.py`), the byte-level BPE tokenizer (8,192 tokens) is trained from scratch on Vietnamese text, and all **11,413,248 parameters** are randomly initialized and trained end-to-end with AdamW.

| | |
|---|---|
| Parameters | 11,413,248 |
| Architecture | Decoder-only Transformer, 6 layers, 8 heads, dim 384, RoPE, Pre-LN, GELU, tied embeddings |
| Context / vocab | 256 training tokens / 8,192 BPE tokens |
| Training tokens | 21,086,208 (20M main + ~1.09M low-LR annealing/polish) |
| Final val loss | 2.94 |
| Formats | PyTorch (`.pt`, ~44 MB) and dynamic INT8 ONNX (~12 MB) |
| Code & demo | https://github.com/dangnhan15550-prog/tuaha2-1.0 |

![Demo chat](demo-chat-v4.png)

## Usage

```bash
pip install -r requirements.txt
python3 scripts/generate.py "Bạn là ai?"
python3 scripts/generate.py --chat
```

Or download the ONNX file and run it fully offline in the browser with [ONNX Runtime Web](https://github.com/microsoft/onnxruntime):

```bash
cd web && python3 -m http.server 8080   # http://localhost:8080, click "Nạp tuaha2 1.0"
```

## Training data

- Vietnamese Wikipedia plaintext ([`ffatty/plaintext-wikipedia-full-vietnamese`](https://huggingface.co/datasets/ffatty/plaintext-wikipedia-full-vietnamese), CC BY-SA 4.0) — 53% of main stream
- Vietnamese Multi-turn Chat Alpaca ([`5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca`](https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca), Apache-2.0) — 35%
- Procedural Vietnamese arithmetic — 10%
- 200 Vietnamese programming lessons — 1.1% (down-weighted to avoid code hallucination)
- 50 curated identity/general Q&A — 0.6%

## Local guardrails in the demo web UI

Short slang prompts, identity facts, exact arithmetic, and code retrieval are handled by transparent deterministic rules (`web/guard.js`, `web/calc.js`, `web/code_snippets.js`), each labeled as a local tool rather than model output. The neural weights alone remain a small 11.4M from-scratch model.

## Important limitations

This is a small research model trained from scratch on 2 CPU cores, not a production chat assistant:
- Reliable on identity questions and familiar phrasing, but **frequently repeats phrases or falls back to memorized snippets** on open-ended or factual questions.
- **Cannot perform arithmetic or multi-step reasoning on its own** — the accompanying web UI delegates numeric expressions to a deterministic JavaScript calculator (`web/calc.js`).
- Does not write complete programs or self-test code. Architecture and training code were written by humans; only the weights were learned from data.
- No up-to-date knowledge. Verify important answers.

## License

Model weights are derived from CC BY-SA 4.0 Wikipedia text, so they are released under **CC BY-SA 4.0**. The ONNX Runtime Web runtime bundled in the GitHub repo is MIT-licensed; the Chat Alpaca dataset is Apache-2.0.
