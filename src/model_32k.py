"""
model_32k.py  -  SLM with 32k vocab and 32k context support.

Changes compared with the old model.py
--------------------------------------
1. vocab_size 16384 -> 32768 (matches tokenizer32k), max_seq 2048 -> 32768
2. rope_theta 10000 -> 500000 (needed so positions far apart stay distinguishable at long context)
3. RMSNorm and RoPE are computed in float32 but return the input dtype, so q/k/v stay bf16
   (faster attention, less memory than the old version where q and k silently became float32)
4. Grouped-query attention uses enable_gqa=True: no repeat_interleave copy of K and V
5. Chunked cross-entropy loss inside the model: the (tokens x 32768) logits tensor is never
   built in full, it is computed 2048 tokens at a time and recomputed in backward.
   Without this a 32k-token sequence would need ~4 GB just for float32 logits.
6. z-loss (tiny penalty on log(sum(exp(logits)))) keeps the logits from drifting, helps bf16 stability
7. Optional gradient checkpointing (model.grad_ckpt = True) so long sequences fit in 8 GB
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    vocab_size: int = 32768        # must match the tokenizer (tokenizer32k) - 32768
    d_model: int = 512             # size of token representation
    n_layers: int = 22             # number of transformer blocks d=20
    n_heads: int = 8               # query heads d=8
    n_kv_heads: int = 2            # key/value heads (GQA) d=2
    head_dim: int = 64             # n_heads * head_dim = d_model
    ffn_dim: int = 1664            # SwiGLU hidden size d=1408
    ple_dim: int = 16              # per-layer-embedding size
    max_seq: int = 32768           # longest sequence the RoPE table supports
    rope_theta: float = 500000.0   # RoPE base frequency (large = better long context)
    norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


def build_rope(max_seq, head_dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq).float()
    angles = torch.outer(positions, inv_freq)
    angles = torch.cat([angles, angles], dim=1)
    return angles.cos(), angles.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    xf = x.float()
    return (xf * cos + rotate_half(xf) * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        c = self.cfg

        q = self.q_proj(x).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        out = out.transpose(1, 2).reshape(B, T, c.n_heads * c.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.ple_gate = nn.Linear(cfg.d_model, cfg.ple_dim, bias=False)
        self.ple_up = nn.Linear(cfg.ple_dim, cfg.d_model, bias=False)
        self.ple_norm = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward(self, x, cos, sin, ple):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.ffn(self.ffn_norm(x))
        g = F.gelu(self.ple_gate(x), approximate="tanh") * ple
        x = x + self.ple_norm(self.ple_up(g))
        return x


class SLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.grad_ckpt = False      # set to True from train script to save activation memory
        self.loss_chunk = 2048      # tokens per logits chunk in the loss

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.ple_table = nn.Embedding(cfg.vocab_size, cfg.n_layers * cfg.ple_dim)
        self.ple_proj = nn.Linear(cfg.d_model, cfg.n_layers * cfg.ple_dim, bias=False)
        self.ple_proj_norm = RMSNorm(cfg.ple_dim, cfg.norm_eps)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # tied embeddings

        cos, sin = build_rope(cfg.max_seq, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight", "ple_up.weight")):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ---- loss on one chunk of tokens: returns (sum of CE, sum of logsumexp^2) ----
    def _ce_chunk(self, h, tgt):
        logits = self.lm_head(h).float()
        lse = torch.logsumexp(logits, dim=-1)
        tgt_logit = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        return (lse - tgt_logit).sum(), lse.pow(2).sum()

    def forward(self, ids, targets=None, z_loss=1e-4):
        """
        targets is None  -> returns logits (B, T, vocab)   (for generation)
        targets given    -> returns (loss, ce)
                            loss = ce + z_loss * mean(logsumexp^2)  (use for backward)
                            ce   = plain cross-entropy              (use for logging / validation)
        """
        B, T = ids.shape
        cfg = self.cfg
        assert T <= cfg.max_seq, f"sequence {T} is longer than max_seq {cfg.max_seq}"

        x = self.tok_emb(ids)

        ple_tok = self.ple_table(ids).view(B, T, cfg.n_layers, cfg.ple_dim)
        ple_tok = ple_tok * math.sqrt(cfg.ple_dim)
        ple_ctx = self.ple_proj(x).view(B, T, cfg.n_layers, cfg.ple_dim)
        ple_ctx = self.ple_proj_norm(ple_ctx)
        ple = (ple_tok + ple_ctx) / math.sqrt(2.0)

        cos, sin = self.cos[:T], self.sin[:T]
        use_ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for i, block in enumerate(self.blocks):
            if use_ckpt:
                x = checkpoint(block, x, cos, sin, ple[:, :, i], use_reentrant=False)
            else:
                x = block(x, cos, sin, ple[:, :, i])

        x = self.final_norm(x)

        if targets is None:
            return self.lm_head(x)

        h = x.reshape(-1, cfg.d_model)
        t = targets.reshape(-1)
        n = h.shape[0]
        ce_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        z_sum = torch.zeros((), device=h.device, dtype=torch.float32)
        for s in range(0, n, self.loss_chunk):
            hs, ts = h[s:s + self.loss_chunk], t[s:s + self.loss_chunk]
            if torch.is_grad_enabled() and self.training:
                a, b = checkpoint(self._ce_chunk, hs, ts, use_reentrant=False)
            else:
                a, b = self._ce_chunk(hs, ts)
            ce_sum = ce_sum + a
            z_sum = z_sum + b
        ce = ce_sum / n
        loss = ce + z_loss * (z_sum / n)
        return loss, ce.detach()


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    ple = model.ple_table.weight.numel()
    return total, ple


if __name__ == "__main__":
    cfg = Config()
    model = SLM(cfg)
    total, ple = count_params(model)
    print(f"total parameters : {total:,}")
    print(f"PLE lookup table : {ple:,}")
    print(f"without PLE table: {total - ple:,}")
    print("weights tied     :", model.lm_head.weight is model.tok_emb.weight)

    ids = torch.randint(0, cfg.vocab_size, (2, 64))
    tgt = torch.randint(0, cfg.vocab_size, (2, 64))

    logits = model(ids)
    print("logits shape     :", tuple(logits.shape))

    ref = F.cross_entropy(logits.float().view(-1, cfg.vocab_size), tgt.view(-1))
    model.loss_chunk = 50          # force several chunks to test the chunked loss
    loss, ce = model(ids, tgt, z_loss=0.0)
    print(f"reference CE     : {ref.item():.5f}")
    print(f"chunked CE       : {ce.item():.5f}   (must match the line above)")
    print(f"random guessing  : {math.log(cfg.vocab_size):.3f}")

    # backward through chunked loss + gradient checkpointing must work
    model.train()
    model.grad_ckpt = True
    loss, ce = model(ids, tgt)
    loss.backward()
    print("backward with grad checkpointing OK")