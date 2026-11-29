"""
Distributed Pipeline Coordinator.

Handles:
- Local EdgeModule (embeddings + LM head)
- Multi-hop INT8 activation transport across independent worker nodes
- Rolling Boundary Activation Buffer for mid-generation failover & KV re-hydration
- Atomic KV-cache truncation across all active stages (for speculative decoding)
- Ephemeral Audit Data Availability buffer for Proof-of-Inference verification
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file

from model import EdgeModule, ModelConfig
from quant import pack_tensor, unpack_tensor
from qwen_model import Qwen2Config, Qwen2EdgeModule


@dataclass
class AuditRecord:
    stage_id: int
    node_id: str
    step_slice_len: int
    x_in_history: torch.Tensor
    y_payload: Dict[str, object]
    receipt: Dict[str, object]
    compute_ms: float = 0.0
    wire_bytes: int = 0


@dataclass
class PipelineStats:
    total_wire_bytes: int = 0
    uncompressed_fp32_bytes: int = 0
    failovers: int = 0
    rehydration_ms: float = 0.0
    audit_records: List[AuditRecord] = field(default_factory=list)


class PipelineCoordinator:
    def __init__(
        self,
        shard_dir: Path,
        stage_peers: Dict[int, List[str]],
        use_int8: bool = True,
    ) -> None:
        self.shard_dir = shard_dir
        self.manifest = json.loads((shard_dir / "manifest.json").read_text())
        self.arch: str = self.manifest.get("arch", "gpt2")
        self.num_stages = len(self.manifest["stages"])
        self.stage_peers = {k: list(v) for k, v in stage_peers.items()}
        self.active_peer_idx: Dict[int, int] = {k: 0 for k in stage_peers}
        self.use_int8 = use_int8

        if self.arch == "qwen2":
            self.config = Qwen2Config.from_dict(self.manifest["config"])
            self.edge = Qwen2EdgeModule(self.config)
        else:
            self.config = ModelConfig.from_dict(self.manifest["config"])
            self.edge = EdgeModule(self.config)
        self.edge.load_state_dict(load_file(str(shard_dir / self.manifest["edge"]["file"])))
        self.edge.eval()

        # Rolling boundary activation buffer: session_id -> stage_id -> list of [1, T_step, D] tensors
        self._boundary_buffers: Dict[str, Dict[int, List[torch.Tensor]]] = {}
        self._session_lengths: Dict[str, int] = {}

    def _post_json(self, base_url: str, path: str, body: dict, timeout: float = 30.0) -> dict:
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _record_boundary(self, session_id: str, stage_id: int, tensor: torch.Tensor) -> torch.Tensor:
        buf = self._boundary_buffers.setdefault(session_id, {}).setdefault(stage_id, [])
        buf.append(tensor.detach().clone())
        return torch.cat(buf, dim=1)

    def _truncate_boundaries(self, session_id: str, new_len: int) -> None:
        if session_id not in self._boundary_buffers:
            return
        for stage_id, chunks in self._boundary_buffers[session_id].items():
            full = torch.cat(chunks, dim=1)
            self._boundary_buffers[session_id][stage_id] = [full[:, :new_len, :].clone()]

    @torch.no_grad()
    def forward_tokens(
        self,
        session_id: str,
        input_ids: torch.Tensor,
        stats: Optional[PipelineStats] = None,
    ) -> torch.Tensor:
        """Run a token chunk through all K remote stages with automatic failover."""
        stats = stats if stats is not None else PipelineStats()
        past_len = self._session_lengths.get(session_id, 0)
        hidden = self.edge.embed(input_ids, past_len=past_len)
        step_len = input_ids.size(1)

        for stage_id in range(self.num_stages):
            full_stage_input = self._record_boundary(session_id, stage_id, hidden)
            payload = pack_tensor(hidden, use_int8=self.use_int8)
            stats.total_wire_bytes += int(payload["wire_bytes"])
            stats.uncompressed_fp32_bytes += hidden.numel() * 4

            peer_list = self.stage_peers[stage_id]
            idx = self.active_peer_idx[stage_id]
            resp = None

            # Try current active peer; on failure, seamlessly fail over + re-hydrate KV cache
            for attempt in range(len(peer_list)):
                candidate_idx = (idx + attempt) % len(peer_list)
                url = peer_list[candidate_idx]
                try:
                    if attempt == 0:
                        resp = self._post_json(
                            url,
                            "/forward",
                            {
                                "session_id": session_id,
                                "x_payload": payload,
                                "use_int8": self.use_int8,
                                "reset_kv": (past_len == 0),
                            },
                        )
                    else:
                        # Failover: replay full cached boundary history in ONE parallel pass
                        # to re-hydrate the backup node's KV cache! (Whitepaper v0.2, Section 4.5)
                        replay_payload = pack_tensor(full_stage_input, use_int8=self.use_int8)
                        resp = self._post_json(
                            url,
                            "/forward",
                            {
                                "session_id": session_id,
                                "x_payload": replay_payload,
                                "use_int8": self.use_int8,
                                "reset_kv": True,
                            },
                        )
                        stats.failovers += 1
                        stats.rehydration_ms += float(resp["compute_ms"])
                        self.active_peer_idx[stage_id] = candidate_idx
                        # Slice only the newly generated step activations for downstream stages
                        full_y = unpack_tensor(resp["y_payload"])
                        step_y = full_y[:, -step_len:, :]
                        resp["y_payload"] = pack_tensor(step_y, use_int8=self.use_int8)
                    break
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                    continue

            if resp is None:
                raise RuntimeError(f"All peers for stage {stage_id} failed!")

            stats.audit_records.append(
                AuditRecord(
                    stage_id=stage_id,
                    node_id=resp["node_id"],
                    step_slice_len=step_len,
                    x_in_history=full_stage_input.clone(),
                    y_payload=resp["y_payload"],
                    receipt=resp["receipt"],
                    compute_ms=float(resp.get("compute_ms", 0.0)),
                    wire_bytes=int(payload["wire_bytes"]),
                )
            )
            hidden = unpack_tensor(resp["y_payload"])

        self._session_lengths[session_id] = past_len + step_len
        return self.edge.unembed(hidden)

    def truncate_session(self, session_id: str, new_len: int) -> None:
        """Atomically roll back KV caches on all active stage workers (speculative rollback)."""
        for stage_id, peer_list in self.stage_peers.items():
            url = peer_list[self.active_peer_idx[stage_id]]
            self._post_json(url, "/kv_truncate", {"session_id": session_id, "new_len": new_len})
        self._truncate_boundaries(session_id, new_len)
        self._session_lengths[session_id] = new_len

    def generate_greedy(
        self,
        session_id: str,
        prompt_ids: List[int],
        max_new_tokens: int,
        on_step=None,
    ) -> Tuple[List[int], PipelineStats]:
        stats = PipelineStats()
        tokens = list(prompt_ids)
        logits = self.forward_tokens(
            session_id,
            torch.tensor([prompt_ids], dtype=torch.long),
            stats=stats,
        )
        next_tok = int(torch.argmax(logits[0, -1]).item())
        tokens.append(next_tok)

        for step in range(1, max_new_tokens):
            if on_step is not None:
                on_step(step)
            logits = self.forward_tokens(
                session_id,
                torch.tensor([[next_tok]], dtype=torch.long),
                stats=stats,
            )
            next_tok = int(torch.argmax(logits[0, -1]).item())
            tokens.append(next_tok)

        return tokens, stats

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        generated_ids: List[int],
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> int:
        scores = logits.to(torch.float32).clone()

        # Repetition penalty (Keskar et al.): penalize already-seen tokens
        if repetition_penalty > 1.0 and generated_ids:
            unique_ids = set(generated_ids)
            for tid in unique_ids:
                if 0 <= tid < scores.numel():
                    if scores[tid] > 0:
                        scores[tid] /= repetition_penalty
                    else:
                        scores[tid] *= repetition_penalty

        if temperature <= 1e-5:
            return int(torch.argmax(scores).item())

        scores = scores / temperature
        probs = torch.softmax(scores, dim=-1)

        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = cum_probs > top_p
            mask[0] = False  # Always keep at least the top token
            sorted_probs[mask] = 0.0
            sorted_probs = sorted_probs / sorted_probs.sum()
            picked = int(torch.multinomial(sorted_probs, num_samples=1).item())
            return int(sorted_indices[picked].item())

        return int(torch.multinomial(probs, num_samples=1).item())

    def generate(
        self,
        session_id: str,
        prompt_ids: List[int],
        max_new_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_ids: Optional[List[int]] = None,
        on_step=None,
    ) -> Tuple[List[int], PipelineStats]:
        """Generate tokens with repetition penalty, temperature, top-p sampling, and EOS stop."""
        eos_set = set(eos_token_ids or self.manifest.get("eos_token_ids", []))
        stats = PipelineStats()
        tokens = list(prompt_ids)

        logits = self.forward_tokens(
            session_id,
            torch.tensor([prompt_ids], dtype=torch.long),
            stats=stats,
        )
        next_tok = self._sample_next_token(
            logits[0, -1],
            tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if next_tok in eos_set:
            return tokens, stats
        tokens.append(next_tok)

        for step in range(1, max_new_tokens):
            if on_step is not None:
                on_step(step)
            logits = self.forward_tokens(
                session_id,
                torch.tensor([[next_tok]], dtype=torch.long),
                stats=stats,
            )
            next_tok = self._sample_next_token(
                logits[0, -1],
                tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            if next_tok in eos_set:
                break
            tokens.append(next_tok)

        return tokens, stats

    def generate_stream(
        self,
        session_id: str,
        prompt_ids: List[int],
        max_new_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        eos_token_ids: Optional[List[int]] = None,
    ):
        """
        Generator yielding `(step_idx, next_tok, step_hops, stats)` after each
        token completes its hop across all K sharded worker nodes.
        """
        eos_set = set(eos_token_ids or self.manifest.get("eos_token_ids", []))
        stats = PipelineStats()
        tokens = list(prompt_ids)

        for step in range(max_new_tokens):
            rec_start = len(stats.audit_records)
            step_input = (
                torch.tensor([prompt_ids], dtype=torch.long)
                if step == 0
                else torch.tensor([[tokens[-1]]], dtype=torch.long)
            )
            logits = self.forward_tokens(session_id, step_input, stats=stats)
            next_tok = self._sample_next_token(
                logits[0, -1],
                tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
            step_recs = stats.audit_records[rec_start:]
            step_hops = [
                {
                    "stage_id": r.stage_id,
                    "node_id": r.node_id,
                    "compute_ms": round(r.compute_ms, 1),
                    "wire_bytes": r.wire_bytes,
                    "receipt": str(r.receipt.get("signature", ""))[:12],
                }
                for r in step_recs
            ]
            if next_tok in eos_set:
                break
            tokens.append(next_tok)
            yield step, next_tok, step_hops, stats
