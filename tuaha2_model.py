"""tuaha2 1.0 — a small decoder-only Transformer written from scratch in PyTorch.

No pretrained architecture or weights are imported. Components:
  * Byte-level BPE tokenizer trained from scratch on Vietnamese text
  * Token embedding + RoPE rotary positional encoding
  * Pre-LN causal multi-head self-attention with optional KV cache
  * GELU feed-forward network
  * Tied input/output embeddings
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 8192
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 384
    n_inner: int = 1024
    max_seq_len: int = 256
    dropout: float = 0.0
    rope_theta: float = 10000.0
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2
    unk_id: int = 3
    user_id: int = 4
    assistant_id: int = 5

    @property
    def head_dim(self):
        return self.n_embd // self.n_head


class Rotary(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
        t = torch.arange(cfg.max_seq_len).float()
        freqs = torch.outer(t, inv)
        self.register_buffer("cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def rotate(x, cos, sin):
        # x: (B, H, T, D)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

    def forward(self, q, k, offset=0):
        Tq, Tk = q.shape[2], k.shape[2]
        q = self.rotate(q, self.cos[:, :, offset:offset + Tq, :],
                        self.sin[:, :, offset:offset + Tq, :])
        k = self.rotate(k, self.cos[:, :, offset:offset + Tk, :],
                        self.sin[:, :, offset:offset + Tk, :])
        return q, k


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.rotary = Rotary(cfg)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=-1)
        q = q.view(B, T, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)
        k = k.view(B, T, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)
        v = v.view(B, T, self.cfg.n_head, self.cfg.head_dim).transpose(1, 2)

        offset = cache[0].shape[2] if cache is not None else 0
        q, k = self.rotary(q, k, offset=offset)
        if cache is not None:
            pk, pv = cache
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)
        new_cache = (k, v) if cache is not None else None

        scale = 1.0 / math.sqrt(self.cfg.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale
        if cache is None:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            att = att.masked_fill(~mask[None, None, :, :], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, cfg.n_inner, bias=False)
        self.proj = nn.Linear(cfg.n_inner, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, caches=None):
        c = caches.get(self) if caches is not None else None
        a, new_c = self.attn(self.ln1(x), cache=c)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        if caches is not None:
            caches[self] = new_c
        return x


class Tuaha2LM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)
        for b in self.blocks:
            nn.init.normal_(b.attn.proj.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(b.mlp.proj.weight, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, caches=None):
        x = self.tok_emb(idx)
        for b in self.blocks:
            x = b(x, caches=caches)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, top_p=0.92,
                 stop_ids=None, use_cache=True):
        self.eval()
        caches = {} if use_cache else None
        for _ in range(max_new_tokens):
            inp = idx if use_cache else idx[:, -self.cfg.max_seq_len:]
            logits = self.forward(inp, caches=caches)[:, -1, :]
            if temperature <= 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                    logits[logits < v[:, [-1]]] = float("-inf")
                if top_p < 1.0:
                    srt, order = torch.sort(logits, descending=True)
                    cum = torch.cumsum(F.softmax(srt, dim=-1), dim=-1)
                    keep = cum <= top_p
                    keep[..., 0] = True  # always keep the most likely token
                    srt = torch.where(keep, srt, torch.full_like(srt, float("-inf")))
                    logits = torch.zeros_like(logits).scatter(-1, order, srt)
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            if stop_ids and int(nxt.item()) in stop_ids:
                break
            if idx.shape[1] >= self.cfg.max_seq_len:
                break
            idx = torch.cat([idx, nxt], dim=1)
        return idx
