"""
Standalone Shard Worker Node.

Loads ONLY its assigned Transformer stage shard from `.safetensors`, verifies
its IPFS CID against `manifest.json`, maintains stateful per-session KV caches,
supports atomic `/kv_truncate` for speculative decoding rollback, emits signed
hop receipts, and supports `--cheat-skip N` to simulate a lazy-node attacker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import torch
from safetensors.torch import load_file

from ipfs_utils import compute_cid
from model import KVCache, ModelConfig, TransformerStage
from quant import hash_payload, pack_tensor, unpack_tensor
from qwen_model import Qwen2Config, Qwen2Stage


class ShardWorkerEngine:
    """Core inference + KV-cache state machine for a single pipeline stage."""

    def __init__(
        self,
        shard_dir: Path,
        stage_id: int,
        node_id: str,
        cheat_skip_layers: int = 0,
    ) -> None:
        manifest = json.loads((shard_dir / "manifest.json").read_text())
        self.arch: str = manifest.get("arch", "gpt2")
        stage_meta = manifest["stages"][stage_id]
        self.stage_id = stage_id
        self.node_id = node_id
        self.expected_cid: str = stage_meta["ipfs_cid"]
        self.cheat_skip_layers = cheat_skip_layers

        shard_path = shard_dir / stage_meta["file"]
        actual_cid = compute_cid(shard_path)
        if actual_cid != self.expected_cid:
            raise RuntimeError(
                f"Shard CID mismatch for stage {stage_id}: expected {self.expected_cid}, got {actual_cid}"
            )

        if self.arch == "qwen2":
            self.config = Qwen2Config.from_dict(manifest["config"])
            self.stage = Qwen2Stage(
                self.config,
                start_layer=stage_meta["start_layer"],
                end_layer=stage_meta["end_layer"],
            )
        else:
            self.config = ModelConfig.from_dict(manifest["config"])
            self.stage = TransformerStage(
                self.config,
                start_layer=stage_meta["start_layer"],
                end_layer=stage_meta["end_layer"],
            )
        self.stage.load_state_dict(load_file(str(shard_path)))
        self.stage.eval()

        self._lock = threading.Lock()
        self._sessions: Dict[str, List[KVCache]] = {}

    @torch.no_grad()
    def forward_step(
        self,
        session_id: str,
        x_payload: Dict[str, object],
        use_int8: bool = True,
        reset_kv: bool = False,
        kv_truncate_to: Optional[int] = None,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        x_in = unpack_tensor(x_payload)
        x_in_hash = hash_payload(x_payload)

        with self._lock:
            if reset_kv:
                self._sessions.pop(session_id, None)
            past_kvs = self._sessions.get(session_id)
            if past_kvs is not None and kv_truncate_to is not None:
                past_kvs = [
                    (k[:, :, :kv_truncate_to, :].contiguous(), v[:, :, :kv_truncate_to, :].contiguous())
                    for (k, v) in past_kvs
                ]

            y_out, present_kvs = self.stage(
                x_in,
                past_kvs=past_kvs,
                cheat_skip_layers=self.cheat_skip_layers,
            )
            self._sessions[session_id] = present_kvs
            kv_len = present_kvs[0][0].size(2)

        y_payload = pack_tensor(y_out, use_int8=use_int8)
        y_out_hash = hash_payload(y_payload)

        # Cryptographic hop commitment receipt (Whitepaper v0.2, Section 6.2)
        receipt_preimage = f"{self.node_id}|{self.stage_id}|{self.expected_cid}|{session_id}|{kv_len}|{x_in_hash}|{y_out_hash}"
        receipt_sig = hashlib.sha256(receipt_preimage.encode("utf-8")).hexdigest()

        return {
            "node_id": self.node_id,
            "stage_id": self.stage_id,
            "shard_cid": self.expected_cid,
            "session_id": session_id,
            "kv_len": kv_len,
            "y_payload": y_payload,
            "receipt": {
                "x_in_hash": x_in_hash,
                "y_out_hash": y_out_hash,
                "shard_cid": self.expected_cid,
                "node_id": self.node_id,
                "signature": receipt_sig,
            },
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def truncate_kv(self, session_id: str, new_len: int) -> Dict[str, object]:
        with self._lock:
            past_kvs = self._sessions.get(session_id)
            if past_kvs is None:
                return {"ok": True, "kv_len": 0}
            if new_len <= 0:
                self._sessions.pop(session_id, None)
                return {"ok": True, "kv_len": 0}
            self._sessions[session_id] = [
                (k[:, :, :new_len, :].contiguous(), v[:, :, :new_len, :].contiguous())
                for (k, v) in past_kvs
            ]
            return {"ok": True, "kv_len": self._sessions[session_id][0][0].size(2)}


def make_handler(engine: ShardWorkerEngine):
    class WorkerHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "node_id": engine.node_id,
                        "stage_id": engine.stage_id,
                        "shard_cid": engine.expected_cid,
                        "cheat_skip_layers": engine.cheat_skip_layers,
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/forward":
                resp = engine.forward_step(
                    session_id=req["session_id"],
                    x_payload=req["x_payload"],
                    use_int8=req.get("use_int8", True),
                    reset_kv=req.get("reset_kv", False),
                    kv_truncate_to=req.get("kv_truncate_to"),
                )
                self._send_json(200, resp)
            elif self.path == "/kv_truncate":
                resp = engine.truncate_kv(req["session_id"], int(req["new_len"]))
                self._send_json(200, resp)
            else:
                self._send_json(404, {"error": "not found"})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # Keep stdout clean for demo output

    return WorkerHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a distributed LLM shard worker node")
    parser.add_argument("--shards", type=Path, default=Path(__file__).parent / "shards")
    parser.add_argument("--stage", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--node-id", type=str, required=True)
    parser.add_argument("--cheat-skip", type=int, default=0, help="Simulate lazy-node attack skipping N layers")
    args = parser.parse_args()

    engine = ShardWorkerEngine(
        shard_dir=args.shards,
        stage_id=args.stage,
        node_id=args.node_id,
        cheat_skip_layers=args.cheat_skip,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    print(
        f"[{args.node_id}] serving stage {args.stage} on 127.0.0.1:{args.port} "
        f"(cid={engine.expected_cid[:20]}..., cheat_skip={args.cheat_skip})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
