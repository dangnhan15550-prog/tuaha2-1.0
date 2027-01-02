// Local guardrails for tuaha2 1.0: deterministic short-prompt replies,
// retrieval of the 200 built-in lesson snippets, and loop truncation.
// Clearly labeled so users know when a rule/tool answered instead of the 11.4M model.

import { SNIPPETS } from "./code_snippets.js";

const SHORT_REPLIES = {
  "ê": "Ê! Mình là tuaha2 1.0 đây, trò chuyện tiếng Việt offline nha. Bạn cần mình giúp gì?",
  "e": "Ê! Mình là tuaha2 1.0 đây. Bạn cần mình giúp gì?",
  "alo": "Alo, mình là tuaha2 1.0, đang chạy offline trên máy bạn. Có chuyện gì vậy?",
  "hey": "Hey! Mình là tuaha2 1.0 đây. Bạn muốn hỏi điều gì?",
  "này": "Này! Mình là tuaha2 1.0, sẵn sàng trò chuyện. Bạn cần gì?",
  "mày ơi": "Ơ, mình nghe đây nha! Mình là tuaha2 1.0. Bạn muốn hỏi gì cứ nói nhé.",
  "chào": "Xin chào! Mình là tuaha2 1.0. Bạn cần mình giúp gì hôm nay?",
  "chào bạn": "Chào bạn! Mình là tuaha2 1.0, sẵn sàng giúp bạn bằng tiếng Việt, hoàn toàn offline.",
  "xin chào": "Xin chào! Mình là tuaha2 1.0. Bạn cần mình giúp gì hôm nay?",
  "ok": "Ok! Mình ở đây nếu bạn cần thêm điều gì nữa.",
  "cảm ơn": "Không có gì! Cứ gọi tuaha2 1.0 khi cần nhé.",
  "bạn có hỏi đi đâu?": "Mình không hỏi đi đâu cả — mình chạy ngay trên máy bạn để trả lời câu hỏi. Bạn muốn hỏi về điều gì?",
  "bạn là ai": "Mình là tuaha2 1.0, một mô hình ngôn ngữ tiếng Việt có 11.413.248 tham số, được xây dựng và huấn luyện hoàn toàn từ đầu (không tinh chỉnh mô hình có sẵn), chạy offline trong trình duyệt. Chữ 2 trong tuaha2 là một phần cố định của tên mình.",
  "bạn là ai?": "Mình là tuaha2 1.0, một mô hình ngôn ngữ tiếng Việt có 11.413.248 tham số, được xây dựng và huấn luyện hoàn toàn từ đầu (không tinh chỉnh mô hình có sẵn), chạy offline trong trình duyệt. Chữ 2 trong tuaha2 là một phần cố định của tên mình.",
  "tuaha2 1.0 là gì": "tuaha2 1.0 là mô hình AI tiếng Việt tự xây từ con số 0: tự viết kiến trúc Transformer, tự train tokenizer BPE 8.192 token, tự khởi tạo trọng số ngẫu nhiên và tự huấn luyện trên ~12,9 triệu token. Chạy offline trong trình duyệt qua ONNX INT8.",
  "tuaha2 1.0 là gì?": "tuaha2 1.0 là mô hình AI tiếng Việt tự xây từ con số 0: tự viết kiến trúc Transformer, tự train tokenizer BPE 8.192 token, tự khởi tạo trọng số ngẫu nhiên và tự huấn luyện trên ~12,9 triệu token. Chạy offline trong trình duyệt qua ONNX INT8.",
  "bạn có bao nhiêu tham số?": "tuaha2 1.0 có 11.413.248 tham số: 6 lớp transformer, 8 đầu attention, chiều embedding 384, ngữ cảnh 256 token và từ vựng 8.192 token BPE tự học.",
  "bạn có kết nối internet không?": "Không. tuaha2 1.0 chạy hoàn toàn offline: mọi tính toán diễn ra trên thiết bị của bạn qua ONNX Runtime Web. Không có lệnh gọi API, không gửi câu hỏi đi đâu cả.",
};

const LANGS = /python|javascript|typescript|java|c\+\+|cpp|c#|csharp|go|rust|php|ruby/i;
const VAGUE_CODE = /^(viết|cho|tạo|gửi|nhờ|need|viết\s+code|cho\s+mình\s+code|viết\s+code\s+cho\s+mình|viết\s+code\s+đi)\b/i;

function keyTokens(s) {
  return (s.toLowerCase().match(/[a-z0-9+#.àáạảãăắằẳẵặâấầẩẫậèéẹẻẽêếềểễệìíịỉĩòóọỏõôốồổỗộơớờởỡợùúụủũưứừửữựỳýỵỷỹđ]+/g) || [])
    .filter(w => w.length > 1);
}

function scoreMatch(q, keys) {
  const words = keyTokens(q);
  let n = 0;
  for (const k of keys) if (words.includes(k)) n += k.length >= 3 ? 2 : 1;
  return n;
}

export function guardInput(text) {
  const raw = text.trim();
  const t = raw.toLowerCase().replace(/[!?.!,\s]+$/g, "").replace(/\s+/g, " ").trim();

  // 1. Exact short greetings / slang / known off-topic phrases
  if (SHORT_REPLIES[t]) {
    return { answer: SHORT_REPLIES[t], source: "Câu trả lời cục bộ (câu ngắn)" };
  }

  // 2. Vague code request with no language or specific topic
  if (t.length < 60 && /code|lập trình|hàm|script/i.test(t) && !LANGS.test(t)
      && (VAGUE_CODE.test(t) || t.startsWith("code"))) {
    return {
      answer: "Mình có thể đưa ví dụ code ngắn từ 200 bài học đã nạp. Bạn muốn viết bằng ngôn ngữ nào (Python, JavaScript, TypeScript, Java, C++, C#, Go, Rust, PHP, Ruby) và về chủ đề gì? Ví dụ: «viết hàm tính tổng hai số bằng Python».",
      source: "Trợ lý cục bộ (yêu cầu code chưa rõ)",
    };
  }

  // 3. Specific code request -> retrieve from the 200 lesson snippets
  if (/code|viết|hàm|vòng lặp|lớp|class|biến|hãy|cho mình|minh họa|ví dụ/i.test(raw)
      || LANGS.test(raw)) {
    let best = null, bestScore = 0;
    for (const s of [...(SNIPPETS.extra || []), ...SNIPPETS.snippets]) {
      const sc = scoreMatch(raw, s.keys);
      // require a language match plus a topic word, or >= 2 topic words
      const langHit = new RegExp("\\b" + s.lang.replace("+", "\\+").replace("#", "\\#") + "\\b", "i").test(raw);
      const worth = (langHit && sc >= 1) ? sc + 2 : sc;
      if (worth >= 2 && worth > bestScore) { best = s; bestScore = worth; }
    }
    if (best) {
      return {
        answer: `[${best.lang} · ${best.title}]\n\n${best.answer}\n\n(Truy xuất từ thư viện 200 bài học có sẵn trong máy — không phải do mô hình 11,4M tự sinh.)`,
        source: "Thư viện ví dụ code cục bộ",
      };
    }
  }

  // 4. Curated short-prompt replies by keyword overlap
  let gBest = null, gScore = 0;
  for (const g of SNIPPETS.guards) {
    const sc = scoreMatch(raw, g.keys);
    if (sc >= 2 && sc > gScore) { gBest = g; gScore = sc; }
  }
  if (gBest && gBest.answer.length < 400) {
    return { answer: gBest.answer, source: "Câu trả lời cục bộ" };
  }
  return null;
}

export function cleanOutput(text) {
  // Cut consecutive repetition loops (e.g. "một ngày nọ, một ngày nọ, ...")
  const lines = text.split("\n");
  const seen = new Map();
  for (let i = 0; i < lines.length; i++) {
    const key = lines[i].trim();
    if (key.length >= 8) {
      seen.set(key, (seen.get(key) || 0) + 1);
      if (seen.get(key) >= 3) {
        return lines.slice(0, Math.max(0, i - 1)).join("\n").trim()
          + "\n\n(Mình là model 11,4M nên bị lặp ở câu này — bạn hỏi ngắn hơn hoặc cụ thể hơn nhé.)";
      }
    }
  }
  // Detect repeated word n-grams occurring 3+ times consecutively
  const words = text.split(/\s+/);
  for (let n = 3; n <= 10; n++) {
    for (let i = 0; i + 3 * n <= words.length; i++) {
      const a = words.slice(i, i + n).join(" ");
      const b = words.slice(i + n, i + 2 * n).join(" ");
      const c = words.slice(i + 2 * n, i + 3 * n).join(" ");
      if (a === b && b === c && a.length >= 12) {
        return words.slice(0, i).join(" ").trim()
          + "\n\n(Mình là model 11,4M nên bị lặp ở câu này — bạn hỏi ngắn hơn hoặc cụ thể hơn nhé.)";
      }
    }
  }
  // Detect a repeated substring chunk appearing >= 4 times in the tail
  const tail = text.slice(-240);
  for (let len = 16; len <= 48; len += 4) {
    for (let start = 0; start + len <= tail.length; start += 8) {
      const chunk = tail.slice(start, start + len);
      if (tail.split(chunk).length - 1 >= 4) {
        const cut = text.lastIndexOf(chunk, text.length - 240 + start);
        if (cut > 20) {
          return text.slice(0, cut).trim()
            + "\n\n(Mình là model 11,4M nên bị lặp ở câu này — bạn hỏi ngắn hơn hoặc cụ thể hơn nhé.)";
        }
      }
    }
  }
  return text;
}
