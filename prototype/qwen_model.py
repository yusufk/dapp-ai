"""
Clean, shardable Qwen2 / Qwen2.5 causal Transformer (RMSNorm, RoPE, GQA, SwiGLU)
with explicit KV-cache management, atomic rollback, and cheat-skip simulation.
Compatible with HuggingFace `Qwen/Qwen2.5-0.5B-Instruct` safetensors weights.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import KVCache


@dataclass
class Qwen2Config:
    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Qwen2Config":
        fields = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**fields)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.to(torch.float32)
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_f * torch.rsqrt(var + self.eps)
        return (x_norm * self.weight.to(torch.float32)).to(orig_dtype)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    past_len: int,
    rope_theta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q [B, Hq, T, D] and k [B, Hkv, T, D]."""
    T = q.size(2)
    head_dim = q.size(3)
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(past_len, past_len + T, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, head_dim]
    cos = emb.cos().unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin = emb.sin().unsqueeze(0).unsqueeze(0).to(q.dtype)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        return torch.cat([-x2, x1], dim=-1)

    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Qwen2Attention(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.n_head = config.num_attention_heads
        self.n_kv_head = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.n_rep = self.n_head // self.n_kv_head
        self.rope_theta = config.rope_theta

        self.q_proj = nn.Linear(config.hidden_size, self.n_head * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv_head * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv_head * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.n_head * self.head_dim, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        B, T, _ = x.shape
        past_len = 0 if past_kv is None else past_kv[0].size(2)

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, past_len=past_len, rope_theta=self.rope_theta)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv: KVCache = (k, v)

        # Expand GQA key/value heads to match query heads
        k_exp = k.repeat_interleave(self.n_rep, dim=1)
        v_exp = v.repeat_interleave(self.n_rep, dim=1)

        total_len = k.size(2)
        att = (q.to(torch.float32) @ k_exp.to(torch.float32).transpose(-2, -1)) * (
            1.0 / math.sqrt(self.head_dim)
        )
        if T > 1:
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            mask = k_pos <= q_pos
            att = att.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        att = F.softmax(att, dim=-1).to(v_exp.dtype)
        y = (att @ v_exp).transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.o_proj(y), present_kv


class Qwen2MLP(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen2Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen2MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        attn_out, present_kv = self.self_attn(self.input_layernorm(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class Qwen2Stage(nn.Module):
    """A contiguous slice of Qwen2 decoder layers [start_layer, end_layer)."""

    def __init__(self, config: Qwen2Config, start_layer: int, end_layer: int) -> None:
        super().__init__()
        self.config = config
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config) for _ in range(end_layer - start_layer)]
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kvs: Optional[List[Optional[KVCache]]] = None,
        cheat_skip_layers: int = 0,
    ) -> Tuple[torch.Tensor, List[KVCache]]:
        if past_kvs is None:
            past_kvs = [None] * len(self.layers)

        present_kvs: List[KVCache] = []
        active_count = max(1, len(self.layers) - cheat_skip_layers)

        for idx, layer in enumerate(self.layers):
            if idx < active_count:
                x, kv = layer(x, past_kv=past_kvs[idx])
                present_kvs.append(kv)
            else:
                prev = past_kvs[idx]
                if prev is not None:
                    present_kvs.append(prev)
                else:
                    B, T, _ = x.shape
                    zeros = torch.zeros(
                        B,
                        self.config.num_key_value_heads,
                        T,
                        self.config.hidden_size // self.config.num_attention_heads,
                        dtype=x.dtype,
                        device=x.device,
                    )
                    present_kvs.append((zeros, zeros))
        return x, present_kvs


class Qwen2EdgeModule(nn.Module):
    """Client/Gateway edge module: token embedding, final RMSNorm, and LM head."""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def embed(self, input_ids: torch.Tensor, past_len: int = 0) -> torch.Tensor:
        del past_len  # Qwen2 uses RoPE inside attention layers, not absolute wpe
        return self.embed_tokens(input_ids)

    def unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden))
