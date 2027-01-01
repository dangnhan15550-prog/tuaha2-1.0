#!/usr/bin/env python3
"""Export tuaha2 1.0 to ONNX and apply dynamic int8 quantization for offline web inference."""
import argparse
import json
import sys
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tuaha2_model import Config, Tuaha2LM

MODEL_DIR = ROOT / "model"
WEB_MODEL = ROOT / "web" / "model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(MODEL_DIR / "tuaha2-1.0.pt"))
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    torch.set_num_threads(1)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**ckpt["cfg"])
    model = Tuaha2LM(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()

    WEB_MODEL.mkdir(parents=True, exist_ok=True)
    raw = WEB_MODEL / "tuaha2-1.0-fp32.onnx"
    q8 = WEB_MODEL / "tuaha2-1.0-int8.onnx"

    dummy = torch.randint(0, cfg.vocab_size, (1, 32), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), str(raw),
            input_names=["idx"], output_names=["logits"],
            dynamic_axes={"idx": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
            opset_version=args.opset, do_constant_folding=True,
        )
    print("Exported FP32 ONNX:", raw.stat().st_size / 1e6, "MB", flush=True)

    # Validate graph and numerical agreement with PyTorch
    onnx.checker.check_model(str(raw))
    import onnxruntime as ort
    sess = ort.InferenceSession(str(raw), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"idx": dummy.numpy()})[0]
    with torch.no_grad():
        ref = model(dummy).numpy()
    print("Max abs diff (PyTorch vs ONNX):", float(abs(out - ref).max()), flush=True)

    quantize_dynamic(str(raw), str(q8), weight_type=QuantType.QInt8,
                     extra_options={"MatMulConstBOnly": True})
    print("Quantized INT8 ONNX:", q8.stat().st_size / 1e6, "MB", flush=True)

    (WEB_MODEL / "model_info.json").write_text(json.dumps({
        "name": "tuaha2 1.0",
        "parameters": model.num_params(),
        "vocab_size": cfg.vocab_size,
        "max_seq_len": cfg.max_seq_len,
        "quantization": "dynamic INT8 (ONNX Runtime)",
        "int8_size_bytes": q8.stat().st_size,
        "training_tokens": ckpt.get("tokens"),
        "val_loss": ckpt.get("val_loss"),
    }, indent=2), encoding="utf-8")
    raw.unlink(missing_ok=True)  # ship only the compact quantized file
    Path(str(raw) + ".data").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
