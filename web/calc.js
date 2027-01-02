// Deterministic arithmetic evaluator for tuaha2 1.0 (no eval, runs offline).
// Handles +, -, *, /, ×, ÷, :, ^, parentheses, decimals, unary minus and
// Vietnamese "x% của y" / "x%".

export function tryCalculate(text) {
  const s = text.trim();
  if (!/\d/.test(s)) return null;

  // Pattern: "x% của y" or "y% của x" or plain "20% của 150"
  const pct = s.match(/(\d+(?:[.,]\d+)?)\s*%\s*(?:của|of)\s*(\d+(?:[.,]\d+)?)/i)
    || s.match(/(\d+(?:[.,]\d+)?)\s*%/);
  if (pct && (/(tính|bao nhiêu|%=|\b\%\b|\scủa\s)/i.test(s) || s.length < 40)) {
    const a = parseFloat(pct[1].replace(",", "."));
    const b = pct[2] ? parseFloat(pct[2].replace(",", ".")) : 100;
    const res = (a / 100) * b;
    return format(`${a}% của ${b} = ${fmt(res)}`, `${a}% × ${b} = ${fmt(res)}`);
  }

  const exprMatch = s.match(/[-+]?[\d.,()\s+\-*/×÷:^]+/);
  const expr = exprMatch ? exprMatch[0].trim() : "";
  if (!expr || !/[+\-*/×÷:^]/.test(expr)) return null;
  const numbers = s.match(/\d+/g) || [];
  if (numbers.length < 2) return null;
  if (s.length > 120) return null;

  try {
    const val = evaluate(expr);
    if (!Number.isFinite(val)) return null;
    return format(`${expr.replace(/\s+/g, " ")} = ${fmt(val)}`, `Kết quả chính xác: ${fmt(val)}`);
  } catch {
    return null;
  }
}

function fmt(n) {
  if (Number.isInteger(n)) return String(n);
  return String(Number(n.toPrecision(12)));
}

function format(headline, detail) {
  return {
    answer: `${headline}\n\n(Được tính chính xác bằng máy tính tích hợp, không đoán bằng mô hình ngôn ngữ.)`,
    detail,
  };
}

function evaluate(src) {
  const s = src.replace(/,/g, ".").replace(/×/g, "*").replace(/÷|:/g, "/").replace(/\s+/g, "");
  let i = 0;
  const peek = () => s[i];
  function number() {
    let neg = false;
    while (peek() === "+" || peek() === "-") { if (peek() === "-") neg = !neg; i++; }
    if (peek() === "(") { i++; const v = expr(); if (peek() !== ")") throw Error(")"); i++; return neg ? -v : v; }
    let t = "";
    while (i < s.length && /[0-9.]/.test(s[i])) t += s[i++];
    if (!t) throw Error("number");
    const v = parseFloat(t);
    if (!Number.isFinite(v)) throw Error("finite");
    return neg ? -v : v;
  }
  function power() {
    let base = number();
    while (peek() === "^") { i++; base = Math.pow(base, power()); }
    return base;
  }
  function term() {
    let v = power();
    while (peek() === "*" || peek() === "/") {
      const op = s[i++]; const r = power();
      if (op === "/" && r === 0) throw Error("div0");
      v = op === "*" ? v * r : v / r;
    }
    return v;
  }
  function expr() {
    let v = term();
    while (peek() === "+" || peek() === "-") {
      const op = s[i++]; const r = term();
      v = op === "+" ? v + r : v - r;
    }
    return v;
  }
  const out = expr();
  if (i !== s.length) throw Error("trailing");
  return out;
}
