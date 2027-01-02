import { Tuaha2Tokenizer } from "./tokenizer.js";
import { tryCalculate } from "./calc.js";
import { guardInput, cleanOutput } from "./guard.js";

const ort = window.ort;
ort.env.wasm.wasmPaths = new URL("vendor/", location.href).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;

const $ = s => document.querySelector(s);
const state = {
  tok: null,
  session: null,
  loading: false,
  generating: false,
  stop: false,
  history: [],
  ctxLimit: 160,
};

function addMessage(role, text) {
  const el = document.createElement("div");
  el.className = "msg " + role;
  const label = document.createElement("div");
  label.className = "role";
  label.textContent = role === "user" ? "Bạn" : "tuaha2 1.0";
  const body = document.createElement("div");
  body.className = "body";
  body.textContent = text;
  el.append(label, body);
  $("#chat").appendChild(el);
  $("#chat").scrollTop = $("#chat").scrollHeight;
  return body;
}

function setStatus(text, kind = "") {
  const el = $("#status");
  el.textContent = text;
  el.className = "status " + kind;
}

async function loadModel() {
  if (state.loading || state.session) return;
  state.loading = true;
  $("#loadBtn").disabled = true;
  try {
    setStatus("Đang nạp tokenizer BPE tiếng Việt...");
    state.tok = await Tuaha2Tokenizer.load("model/tokenizer/tokenizer.json");
    setStatus("Đang nạp trọng số tuaha2 1.0 (INT8, ~12 MB)...");
    state.session = await ort.InferenceSession.create("model/tuaha2-1.0-int8.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    setStatus("● Sẵn sàng — chạy 100% offline trên thiết bị này", "ok");
    $("#loadBtn").textContent = "Đã nạp model";
    $("#loadBtn").classList.add("loaded");
    $("#sendBtn").disabled = false;
    $("#prompt").disabled = false;
    $("#prompt").placeholder = "Hỏi tuaha2 1.0 bằng tiếng Việt...";
    $("#prompt").focus();
  } catch (e) {
    console.error(e);
    setStatus("Lỗi nạp model: " + e.message + " — hãy chạy qua máy chủ cục bộ (xem README)", "err");
    $("#loadBtn").disabled = false;
    $("#loadBtn").textContent = "Thử nạp lại";
  } finally {
    state.loading = false;
  }
}

function sample(logits, temperature, topK, topP) {
  const raw = Array.from(logits);
  let best = 0;
  for (let i = 1; i < raw.length; i++) if (raw[i] > raw[best]) best = i;
  if (temperature <= 0.01) return best;
  const mx = raw[best];
  let arr = raw.map(z => Math.exp((z - mx) / temperature));
  const sum = arr.reduce((a, b) => a + b, 0);
  arr = arr.map(p => p / sum);

  if (topK > 0 && topK < arr.length) {
    const idx = Array.from({ length: arr.length }, (_, i) => i)
      .sort((a, b) => arr[b] - arr[a]).slice(0, topK);
    const mask = new Float64Array(arr.length);
    for (const i of idx) mask[i] = arr[i];
    const s = mask.reduce((a, b) => a + b, 0);
    arr = Array.from(mask, v => v / s);
  }
  if (topP < 1) {
    const idx = Array.from({ length: arr.length }, (_, i) => i)
      .sort((a, b) => arr[b] - arr[a]);
    let acc = 0, cut = idx.length;
    for (let k = 0; k < idx.length; k++) {
      acc += arr[idx[k]];
      if (acc > topP) { cut = k + 1; break; }
    }
    const mask = new Float64Array(arr.length);
    for (let k = 0; k < cut; k++) mask[idx[k]] = arr[idx[k]];
    const s = mask.reduce((a, b) => a + b, 0);
    arr = Array.from(mask, v => v / s);
  }
  let r = Math.random();
  for (let i = 0; i < arr.length; i++) {
    r -= arr[i];
    if (r <= 0) return i;
  }
  return arr.length - 1;
}

async function generate(promptText) {
  if (!state.session || state.generating) return;
  state.generating = true;
  state.stop = false;
  $("#sendBtn").disabled = true;
  $("#stopBtn").disabled = false;

  // Deterministic calculator handles arithmetic exactly (the 11.4M model alone
  // cannot be trusted with multi-digit math).
  const calc = tryCalculate(promptText);
  if (calc) {
    const body = addMessage("assistant", calc.answer);
    body.parentElement.querySelector(".role").textContent = "tuaha2 1.0 · Máy tính";
    setStatus("● Tính toán chính xác bằng công cụ cục bộ · offline", "ok");
    state.history.push({ q: promptText, a: calc.answer });
    state.generating = false;
    $("#sendBtn").disabled = false;
    $("#stopBtn").disabled = true;
    return;
  }

  // Deterministic guardrails for short/slang prompts and code retrieval from
  // the 200 built-in lessons (the 11.4M model alone is not reliable here).
  const guard = guardInput(promptText);
  if (guard) {
    const body = addMessage("assistant", guard.answer);
    body.parentElement.querySelector(".role").textContent = "tuaha2 1.0 · " + guard.source;
    setStatus("● " + guard.source + " · offline", "ok");
    state.history.push({ q: promptText, a: guard.answer });
    state.generating = false;
    $("#sendBtn").disabled = false;
    $("#stopBtn").disabled = true;
    return;
  }

  const temp = parseFloat($("#temperature").value);
  const topK = parseInt($("#topk").value, 10);
  const maxNew = parseInt($("#maxnew").value, 10);
  const tok = state.tok;

  // Build token IDs identically to the training stream (special tokens as IDs,
  // never as literal text): <|bos|><|user|>Q<|assistant|>A<|eos|>...
  let ids = [tok.bos];
  for (const t of state.history.slice(-3)) {
    ids.push(tok.user, ...tok.encode(t.q), tok.assistant, ...tok.encode(t.a), tok.eos);
  }
  ids.push(tok.user, ...tok.encode(promptText), tok.assistant);
  const maxCtx = state.ctxLimit;
  if (ids.length > maxCtx - maxNew) ids = ids.slice(ids.length - (maxCtx - maxNew));

  const outEl = addMessage("assistant", "");
  const t0 = performance.now();
  let generated = [];
  let tokenCount = 0;

  for (let i = 0; i < maxNew; i++) {
    if (state.stop) break;
    const input = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
    const feeds = {};
    feeds[state.session.inputNames[0]] = input;
    let logits;
    try {
      const out = await state.session.run(feeds);
      logits = out[state.session.outputNames[0]].data;
    } catch (e) {
      console.error(e);
      outEl.textContent += "\n[Lỗi suy luận: " + e.message + "]";
      break;
    }
    const last = (ids.length - 1) * tok.vocabSize;
    const next = sample(logits.subarray(last, last + tok.vocabSize), temp, topK, 0.92);
    if (next === tok.eos || next === tok.user || next === tok.bos) break;
    generated.push(next);
    tokenCount++;
    ids.push(next);
    if (ids.length >= maxCtx) break;
    if (tokenCount % 3 === 0 || i === maxNew - 1) {
      outEl.textContent = tok.decode(generated);
      $("#chat").scrollTop = $("#chat").scrollHeight;
    }
    await new Promise(r => setTimeout(r, 0));
  }
  const answer = cleanOutput(tok.decode(generated).trim());
  outEl.textContent = answer || "(không tạo được câu trả lời — thử đổi prompt hoặc tăng nhiệt độ)";
  const dt = (performance.now() - t0) / 1000;
  setStatus(`● Xong: ${tokenCount} token trong ${dt.toFixed(1)}s (${(tokenCount / Math.max(dt, 0.01)).toFixed(1)} tok/s) · offline`, "ok");
  state.history.push({ q: promptText, a: answer });
  state.generating = false;
  $("#sendBtn").disabled = false;
  $("#stopBtn").disabled = true;
}

function bind() {
  $("#loadBtn").addEventListener("click", loadModel);
  $("#sendBtn").addEventListener("click", send);
  $("#stopBtn").addEventListener("click", () => { state.stop = true; });
  $("#prompt").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
  });
  $("#clearBtn").addEventListener("click", () => {
    $("#chat").innerHTML = '<div class="msg assistant"><div class="role">tuaha2 1.0</div><div class="body">Xin chào! Mình là <b>tuaha2 1.0</b> — mô hình AI tiếng Việt tự xây dựng từ đầu, chạy hoàn toàn offline. Hãy nạp model rồi đặt câu hỏi nhé.</div></div>';
    state.history = [];
  });
  $("#exportBtn").addEventListener("click", () => {
    const text = state.history.map(h => `Bạn: ${h.q}\n\ntuaha2 1.0: ${h.a}`).join("\n\n---\n\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    a.download = "tuaha2-1.0-hoi-thoai.txt";
    a.click();
  });
}

function send() {
  const val = $("#prompt").value.trim();
  if (!val || !state.session || state.generating) return;
  $("#prompt").value = "";
  addMessage("user", val);
  generate(val);
}

bind();
setStatus("Chưa nạp model — bấm «Nạp tuaha2 1.0» để bắt đầu");
