// Byte-level BPE tokenizer for tuaha2 1.0.
// Runs purely in the browser on the tokenizer.json produced by scripts/train_tokenizer.py.

const PRE_TOKENIZE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: false });

function bytesToUnicode() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  for (let i = 0; i < bs.length; i++) map.set(bs[i], String.fromCharCode(cs[i]));
  return map;
}

const BYTE_TO_CHAR = bytesToUnicode();
const CHAR_TO_BYTE = new Map([...BYTE_TO_CHAR].map(([b, c]) => [c, b]));

export class Tuaha2Tokenizer {
  constructor(json) {
    this.vocab = json.model.vocab;
    this.ranks = new Map();
    json.model.merges.forEach((m, i) => {
      const pair = Array.isArray(m) ? m.join(" ") : m;
      this.ranks.set(pair, i);
    });
    this.special = new Map();
    for (const a of json.added_tokens || []) this.special.set(a.content, a.id);
    this.vocabSize = Math.max(0, ...Object.values(this.vocab)) + 1;
    this.idToToken = new Array(this.vocabSize);
    for (const [tok, id] of Object.entries(this.vocab)) this.idToToken[id] = tok;
    for (const a of json.added_tokens || []) this.idToToken[a.id] = a.content;
    this.bos = this.special.get("<|bos|>") ?? 1;
    this.eos = this.special.get("<|eos|>") ?? 2;
    this.user = this.special.get("<|user|>") ?? 4;
    this.assistant = this.special.get("<|assistant|>") ?? 5;
  }

  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error("Không tải được tokenizer: HTTP " + res.status);
    return new Tuaha2Tokenizer(await res.json());
  }

  bpe(word) {
    let parts = [...word].map(c => BYTE_TO_CHAR.get(c.charCodeAt(0)) ?? c);
    while (parts.length > 1) {
      let best = Infinity, bestIdx = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + " " + parts[i + 1]);
        if (r !== undefined && r < best) { best = r; bestIdx = i; }
      }
      if (bestIdx === -1) break;
      parts.splice(bestIdx, 2, parts[bestIdx] + parts[bestIdx + 1]);
    }
    return parts;
  }

  encode(text, addSpecial = false) {
    const ids = [];
    if (addSpecial) ids.push(this.bos);
    const pieces = text.match(PRE_TOKENIZE) || [];
    for (const piece of pieces) {
      const mapped = [...encoder.encode(piece)].map(b => BYTE_TO_CHAR.get(b)).join("");
      for (const tok of this.bpe(mapped)) {
        const id = this.special.get(tok) ?? this.vocab[tok];
        if (id !== undefined) ids.push(id);
        else if (this.special.get("<|unk|>") !== undefined) ids.push(this.special.get("<|unk|>"));
      }
    }
    return ids;
  }

  decode(ids, skipSpecial = true) {
    let out = "";
    for (const id of ids) {
      const tok = this.idToToken[id];
      if (tok === undefined) continue;
      if (skipSpecial && this.special.has(tok)) continue;
      out += tok;
    }
    const bytes = [...out].map(c => CHAR_TO_BYTE.get(c)).filter(b => b !== undefined);
    return decoder.decode(new Uint8Array(bytes));
  }
}
