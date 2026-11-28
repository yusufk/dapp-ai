"""
Clean, shardable causal Transformer (GPT-2 style) with explicit KV-cache
management and atomic KV-cache truncation for distributed pipeline inference.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 1024
    n_layer: int = 12
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 512

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(**data)


KVCache = Tuple[torch.Tensor, torch.Tensor]  # (K, V) each [B, n_head, T, head_dim]


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv: KVCache = (k, v)
        total_len = k.size(2)
        past_len = total_len - T

        # Scaled dot-product attention with explicit causal mask supporting past_kv
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if T > 1:
            # Query position i (0..T-1) corresponds to absolute position past_len + i
            q_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            att = att.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y), present_kv


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[KVCache] = None,
    ) -> Tuple[torch.Tensor, KVCache]:
        attn_out, present_kv = self.attn(self.ln_1(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class TransformerStage(nn.Module):
    """A contiguous slice of Transformer blocks [start_layer, end_layer)."""

    def __init__(self, config: ModelConfig, start_layer: int, end_layer: int) -> None:
        super().__init__()
        self.config = config
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(end_layer - start_layer)]
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kvs: Optional[List[Optional[KVCache]]] = None,
        cheat_skip_layers: int = 0,
    ) -> Tuple[torch.Tensor, List[KVCache]]:
        if past_kvs is None:
            past_kvs = [None] * len(self.blocks)

        present_kvs: List[KVCache] = []
        active_count = max(1, len(self.blocks) - cheat_skip_layers)

        for idx, block in enumerate(self.blocks):
            if idx < active_count:
                x, kv = block(x, past_kv=past_kvs[idx])
                present_kvs.append(kv)
            else:
                # Simulated lazy-node attack: skip remaining layers
                prev = past_kvs[idx]
                if prev is not None:
                    present_kvs.append(prev)
                else:
                    B, T, _ = x.shape
                    zeros = torch.zeros(
                        B,
                        self.config.n_head,
                        T,
                        self.config.n_embd // self.config.n_head,
                        dtype=x.dtype,
                        device=x.device,
                    )
                    present_kvs.append((zeros, zeros))
        return x, present_kvs


class EdgeModule(nn.Module):
    """Client/Gateway edge module: token + position embeddings and final LM head."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def embed(self, input_ids: torch.Tensor, past_len: int = 0) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(past_len, past_len + T, device=input_ids.device).unsqueeze(0)
        return self.wte(input_ids) + self.wpe(pos)

    def unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.ln_f(hidden))


class FullTransformer(nn.Module):
    """Monolithic reference Transformer used for sharding and equivalence testing."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.edge = EdgeModule(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kvs: Optional[List[Optional[KVCache]]] = None,
    ) -> Tuple[torch.Tensor, List[KVCache]]:
        past_len = 0 if (past_kvs is None or past_kvs[0] is None) else past_kvs[0][0].size(2)
        x = self.edge.embed(input_ids, past_len=past_len)
        if past_kvs is None:
            past_kvs = [None] * len(self.blocks)
        present_kvs: List[KVCache] = []
        for idx, block in enumerate(self.blocks):
            x, kv = block(x, past_kv=past_kvs[idx])
            present_kvs.append(kv)
        logits = self.edge.unembed(x)
        return logits, present_kvs
