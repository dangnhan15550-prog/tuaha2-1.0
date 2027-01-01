# tuaha2 1.0

> **Mô hình AI tiếng Việt tự xây dựng từ con số 0 — chạy hoàn toàn offline trong trình duyệt.**
> Giữ nguyên chữ `2` trong tên **tuaha2 1.0**.

`tuaha2 1.0` **không phải fine-tuning** và **không nạp trọng số có sẵn**. Mọi thành phần đều được tạo mới trong dự án này:

| Thành phần | Cách làm |
|---|---|
| Tokenizer | BPE byte-level **tự huấn luyện** trên 8M ký tự tiếng Việt (8.192 token) |
| Kiến trúc | Transformer decoder-only **tự viết** trong `tuaha2_model.py`: RoPE, Pre-LN, causal self-attention, GELU MLP, tied embeddings |
| Trọng số | **Khởi tạo ngẫu nhiên** (`N(0, 0.02)`), huấn luyện bằng AdamW từ đầu |
| Dữ liệu | 12,39 triệu token: Wikipedia tiếng Việt + 200 bài học lập trình + 47 Q&A nhận diện |
| Huấn luyện | 10M token (loss 9,07 → ~3,4, val_loss 4,36) + 2 giai đoạn hạ nhiệt LR trên dữ liệu sạch |
| Xuất bản | ONNX INT8 (~12 MB) + ONNX Runtime Web vendored locally → **không CDN, không API** |

**Quy mô:** 11.413.248 tham số · 6 lớp · 8 đầu attention · chiều embedding 384 · ngữ cảnh 256 token · từ vựng 8.192.

## Chạy offline

```bash
cd web
python3 -m http.server 8080
# mở http://localhost:8080 → bấm "Nạp tuaha2 1.0"
```

Sau khi trang đã nạp xong, bạn có thể **ngắt Internet** và tiếp tục dùng bình thường. Mọi phép tính chạy trên CPU/WASM của chính trình duyệt; câu hỏi không được gửi đi đâu.

> Cần máy chủ cục bộ vì trình duyệt chặn `fetch()` với `file://`. Chỉ cần mở `localhost` để nạp file, bản thân mô hình không kết nối mạng.

## Huấn luyện lại từ đầu

```bash
python3 -m pip install -r requirements.txt

# 1. Tải corpus tiếng Việt (xem scripts/fetch_corpus.py) vào work/corpus/vi_clean.txt
# 2. Tự train BPE tokenizer
python3 scripts/train_tokenizer.py
# 3. Tokenize corpus thành luồng uint32
python3 scripts/prepare_data.py --max-tokens 14000000 --qa-repeat 40
# 4. Train từ trọng số ngẫu nhiên
python3 scripts/train.py --max-tokens 10000000 --batch-size 2 --grad-accum 4
# 5. Giai đoạn hạ nhiệt LR trên dữ liệu sạch (vẫn là quá trình train từ đầu)
python3 scripts/prepare_anneal.py
python3 scripts/anneal.py --max-tokens 1200000
# 6. Xuất ONNX INT8 cho web
python3 scripts/export_onnx.py
```

Số liệu huấn luyện thực tế nằm ở `data/training_report.json`.

## Cấu trúc

```
tuaha2_model.py            Kiến trúc Transformer tự viết (PyTorch)
model/
  config.json              Cấu hình kiến trúc
  tuaha2-1.0.pt            Trọng số PyTorch đã huấn luyện
  tokenizer/tokenizer.json BPE tự học
web/
  index.html, app.js, tokenizer.js   Giao diện + inference offline
  vendor/                  ONNX Runtime Web (local, không CDN)
  model/tuaha2-1.0-int8.onnx
scripts/                   Tạo corpus, train tokenizer, prepare, train, export
data/                      identity.jsonl, courses.json, training_report.json
```

## Giới hạn cần biết

Đây là mô hình **nhỏ (11,4M tham số) huấn luyện từ đầu trên ~10M token với CPU**, nên:
- Có thể viết được câu tiếng Việt, trả lời nhận diện và các chủ đề đã thấy trong corpus/bài học, nhưng **chưa mượt và chưa chính xác như LLM lớn**.
- Không có kiến thức thời sự, không suy luận dài, dễ lặp từ ở câu trả lời dài.
- Muốn mạnh hơn: tăng `n_layer`/`n_embd`, tăng số token huấn luyện lên hàng trăm triệu/đấu phần tỷ và dùng GPU — cùng một mã nguồn này vẫn chạy được.

## Nguồn dữ liệu & bản quyền

- **Wikipedia tiếng Việt** qua `ffatty/plaintext-wikipedia-full-vietnamese` (dựa trên bản dump của Wikimedia Foundation), giấy phép **CC BY-SA 4.0**. Văn bản đã được lọc và dùng để huấn luyện; khi phân phối lại dữ liệu hoặc tác phẩm phái sinh cần tuân thủ CC BY-SA 4.0 và ghi nguồn.
- `data/courses.json`: 200 bài học lập trình tiếng Việt (10 ngôn ngữ × 20 bài).
- `data/identity.jsonl`: 47 cặp hỏi/đáp nhận diện do dự án tự soạn.
- `web/vendor/`: ONNX Runtime Web © Microsoft, giấy phép MIT.

---
**tuaha2 1.0** — tự viết, tự train, tự chạy.
