"""
Per-token dynamic INT8 activation quantization and binary wire serialization
(Whitepaper v0.2, Section 4.2).
"""

from __future__ import annotations

import base64
import hashlib
from typing import Dict, Tuple

import numpy as np
import torch


def quantize_int8(tensor: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """
    Dynamically quantize a [B, T, D] float activation tensor per token to INT8
    with FP16 scale factors (2x smaller than FP16, 4x smaller than FP32).
    """
    arr = tensor.detach().to(torch.float32).cpu().numpy()
    max_abs = np.max(np.abs(arr), axis=-1, keepdims=True)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float16)
    q = np.clip(np.round(arr / scales.astype(np.float32)), -127, 127).astype(np.int8)
    return q, scales


def dequantize_int8(q: np.ndarray, scales: np.ndarray) -> torch.Tensor:
    """Reconstruct FP32 tensor from INT8 activations and FP16 per-token scales."""
    arr = q.astype(np.float32) * scales.astype(np.float32)
    return torch.from_numpy(arr)


def pack_tensor(tensor: torch.Tensor, use_int8: bool = True) -> Dict[str, object]:
    """Serialize a tensor into a JSON-safe wire payload with raw byte stats."""
    shape = list(tensor.shape)
    if use_int8:
        q, scales = quantize_int8(tensor)
        q_bytes = q.tobytes()
        s_bytes = scales.tobytes()
        return {
            "encoding": "int8",
            "shape": shape,
            "data_b64": base64.b64encode(q_bytes).decode("ascii"),
            "scales_b64": base64.b64encode(s_bytes).decode("ascii"),
            "wire_bytes": len(q_bytes) + len(s_bytes),
        }
    arr = tensor.detach().to(torch.float32).cpu().numpy()
    raw = arr.tobytes()
    return {
        "encoding": "fp32",
        "shape": shape,
        "data_b64": base64.b64encode(raw).decode("ascii"),
        "wire_bytes": len(raw),
    }


def unpack_tensor(payload: Dict[str, object]) -> torch.Tensor:
    """Deserialize a wire payload back into a PyTorch tensor."""
    shape = tuple(payload["shape"])  # type: ignore[arg-type]
    raw = base64.b64decode(payload["data_b64"])  # type: ignore[arg-type]
    if payload["encoding"] == "int8":
        q = np.frombuffer(raw, dtype=np.int8).reshape(shape)
        scale_shape = shape[:-1] + (1,)
        s_raw = base64.b64decode(payload["scales_b64"])  # type: ignore[arg-type]
        scales = np.frombuffer(s_raw, dtype=np.float16).reshape(scale_shape)
        return dequantize_int8(q, scales)
    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    return torch.from_numpy(arr)


def hash_payload(payload: Dict[str, object]) -> str:
    """Deterministic SHA-256 commitment over a serialized activation payload."""
    h = hashlib.sha256()
    h.update(str(payload["encoding"]).encode("utf-8"))
    h.update(str(payload["shape"]).encode("utf-8"))
    h.update(str(payload["data_b64"]).encode("utf-8"))
    if "scales_b64" in payload:
        h.update(str(payload["scales_b64"]).encode("utf-8"))
    return h.hexdigest()
