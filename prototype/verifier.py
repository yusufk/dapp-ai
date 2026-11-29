"""
Proof-of-Inference (PoI) Verifier implementing Tolerance-Bounded Proof of Sampling
and Seeded Forced-Error Traps (Whitepaper v0.2, Sections 6.3–6.5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file

from ipfs_utils import compute_cid
from model import ModelConfig, TransformerStage
from quant import unpack_tensor
from qwen_model import Qwen2Config, Qwen2Stage


@dataclass
class AuditResult:
    node_id: str
    stage_id: int
    cosine_similarity: float
    relative_l2_error: float
    passed: bool
    slash_recommended: bool
    reason: str


class ProofOfInferenceVerifier:
    """
    Re-executes sampled stage hops against canonical IPFS-verified shard weights
    and checks directional alignment (cosine similarity) + magnitude consistency
    (relative L2 error) within calibrated hardware/quantization tolerance bounds.
    """

    def __init__(
        self,
        shard_dir: Path,
        tau_cos: float = 0.05,   # Requires residual-delta cosine_sim >= 0.95
        tau_rel: float = 0.20,   # Requires residual-delta rel_l2 <= 0.20 (accounts for INT8 wire quant)
    ) -> None:
        self.shard_dir = shard_dir
        self.tau_cos = tau_cos
        self.tau_rel = tau_rel
        self.manifest = json.loads((shard_dir / "manifest.json").read_text())
        self.arch: str = self.manifest.get("arch", "gpt2")
        self.config = (
            Qwen2Config.from_dict(self.manifest["config"])
            if self.arch == "qwen2"
            else ModelConfig.from_dict(self.manifest["config"])
        )
        self._stages: Dict[int, torch.nn.Module] = {}

    def _get_stage(self, stage_id: int) -> torch.nn.Module:
        if stage_id not in self._stages:
            meta = self.manifest["stages"][stage_id]
            shard_path = self.shard_dir / meta["file"]
            assert compute_cid(shard_path) == meta["ipfs_cid"], "Canonical shard CID corrupted!"
            if self.arch == "qwen2":
                stage: torch.nn.Module = Qwen2Stage(self.config, meta["start_layer"], meta["end_layer"])
            else:
                stage = TransformerStage(self.config, meta["start_layer"], meta["end_layer"])
            stage.load_state_dict(load_file(str(shard_path)))
            stage.eval()
            self._stages[stage_id] = stage
        return self._stages[stage_id]

    @torch.no_grad()
    def audit_hop(
        self,
        stage_id: int,
        node_id: str,
        x_in_full_history: torch.Tensor,
        reported_y_payload: Dict[str, object],
        step_slice_len: int,
    ) -> AuditResult:
        """
        Re-run stage `stage_id` on the exact full boundary input history up to
        this step, slice the last `step_slice_len` tokens, and compare against
        the worker's committed output activation.
        """
        stage = self._get_stage(stage_id)
        y_ref_all, _ = stage(x_in_full_history, past_kvs=None, cheat_skip_layers=0)
        x_step = x_in_full_history[:, -step_slice_len:, :].reshape(-1).to(torch.float32)
        y_ref = y_ref_all[:, -step_slice_len:, :].reshape(-1).to(torch.float32)
        y_rep = unpack_tensor(reported_y_payload).reshape(-1).to(torch.float32)

        # Residual-Delta Verification: subtract the input identity shortcut X_i so
        # large pretrained residual stream norms cannot mask skipped layers!
        delta_ref = y_ref - x_step
        delta_rep = y_rep - x_step

        cos_sim = torch.nn.functional.cosine_similarity(
            delta_rep.unsqueeze(0), delta_ref.unsqueeze(0)
        ).item()
        rel_l2 = (
            torch.norm(delta_rep - delta_ref, p=2) / (torch.norm(delta_ref, p=2) + 1e-8)
        ).item()

        passed = (cos_sim >= (1.0 - self.tau_cos)) and (rel_l2 <= self.tau_rel)
        reason = (
            "Within calibrated FP/INT8 tolerance envelope"
            if passed
            else f"FRAUD DETECTED: cos_sim={cos_sim:.4f} (min {1-self.tau_cos:.4f}), rel_l2={rel_l2:.4f} (max {self.tau_rel:.4f})"
        )
        return AuditResult(
            node_id=node_id,
            stage_id=stage_id,
            cosine_similarity=cos_sim,
            relative_l2_error=rel_l2,
            passed=passed,
            slash_recommended=not passed,
            reason=reason,
        )

    @torch.no_grad()
    def generate_seeded_trap(
        self,
        stage_id: int,
        x_in_full_history: torch.Tensor,
        step_slice_len: int,
    ) -> torch.Tensor:
        """
        Generate a forced-error trap output (simulating 2 skipped layers) to
        catch lazy rubber-stamping verifiers (Whitepaper v0.2, Section 6.5).
        """
        stage = self._get_stage(stage_id)
        y_bad_all, _ = stage(x_in_full_history, past_kvs=None, cheat_skip_layers=2)
        return y_bad_all[:, -step_slice_len:, :]
