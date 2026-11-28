"""
Phase 3 Full-Stack dApp Backend (`dapp/server.py`).

Bridges:
  - Interactive Web Chat UI (`dapp/index.html`)
  - 3-node pretrained GPT-2 sharded inference swarm (+ optional cheating Stage-1 worker)
  - Live Ethereum L2 smart contracts on local Hardhat node via `dapp/chain_bridge.js`:
      * `ModelRegistry`: canonical IPFS CIDv1s & PoI bounds
      * `TicketBroker`: live on-chain probabilistic lottery micropayments per prompt
      * `StakingCourt`: live on-chain Residual-Delta PoI fraud slashing
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

import tiktoken
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
PROTO_DIR = ROOT_DIR / "prototype"
DAPP_DIR = Path(__file__).resolve().parent
SHARD_DIR = PROTO_DIR / "shards_gpt2"

if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

from coordinator import PipelineCoordinator  # noqa: E402
from verifier import ProofOfInferenceVerifier  # noqa: E402

app = FastAPI(title="dapp-ai Local Full-Stack dApp")

_enc = tiktoken.get_encoding("gpt2")
_verifier: ProofOfInferenceVerifier | None = None
_nonce_lock = threading.Lock()
_ticket_nonce = 100


class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 24
    use_cheater: bool = False


def _run_bridge(*args: str) -> Dict[str, Any]:
    proc = subprocess.run(
        ["node", str(DAPP_DIR / "chain_bridge.js"), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"chain_bridge failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return json.loads(proc.stdout.strip())


def _next_nonce() -> int:
    global _ticket_nonce
    with _nonce_lock:
        _ticket_nonce += 1
        return _ticket_nonce


def _get_verifier() -> ProofOfInferenceVerifier:
    global _verifier
    if _verifier is None:
        _verifier = ProofOfInferenceVerifier(SHARD_DIR)
    return _verifier


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (DAPP_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    try:
        return _run_bridge("state")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    max_tokens = max(4, min(64, req.max_tokens))

    stage1_url = "http://127.0.0.1:18303" if req.use_cheater else "http://127.0.0.1:18301"
    stage1_worker_key = "cheater1" if req.use_cheater else "worker1"

    coord = PipelineCoordinator(
        SHARD_DIR,
        stage_peers={
            0: ["http://127.0.0.1:18300"],
            1: [stage1_url],
            2: ["http://127.0.0.1:18302"],
        },
        use_int8=True,
    )

    prompt_ids = _enc.encode(prompt)
    session_id = f"dapp-{int(time.time() * 1000)}"

    t0 = time.perf_counter()
    out_ids, stats = coord.generate_greedy(session_id, prompt_ids, max_new_tokens=max_tokens)
    elapsed = time.perf_counter() - t0
    full_text = _enc.decode(out_ids)
    completion_text = _enc.decode(out_ids[len(prompt_ids) :])

    # Run Residual-Delta Proof-of-Inference audit on Stage 1
    verifier = _get_verifier()
    stage1_rec = [r for r in stats.audit_records if r.stage_id == 1][-1]
    audit = verifier.audit_hop(
        stage_id=1,
        node_id=stage1_rec.node_id,
        x_in_full_history=stage1_rec.x_in_history,
        reported_y_payload=stage1_rec.y_payload,
        step_slice_len=stage1_rec.step_slice_len,
    )

    # Settle on-chain:
    # - Honest stages 0 & 2 always earn probabilistic lottery ticket payouts
    # - Stage 1 earns payout if PoI passed; otherwise triggers LIVE on-chain StakingCourt.slashWorker()!
    payouts = []
    slash_event = None
    try:
        for wkey in ("worker0", "worker2"):
            payouts.append(_run_bridge("pay", wkey, "1.0", str(_next_nonce())))
        if audit.passed:
            payouts.append(_run_bridge("pay", stage1_worker_key, "1.0", str(_next_nonce())))
        else:
            slash_event = _run_bridge("slash", stage1_worker_key)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"On-chain settlement failed: {exc}") from exc

    chain_state = _run_bridge("state")
    compression = stats.uncompressed_fp32_bytes / max(1, stats.total_wire_bytes)

    return {
        "prompt": prompt,
        "completion": completion_text,
        "full_text": full_text,
        "metrics": {
            "generated_tokens": max_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": round(max_tokens / max(1e-6, elapsed), 1),
            "wire_bytes_int8": stats.total_wire_bytes,
            "wire_bytes_fp32": stats.uncompressed_fp32_bytes,
            "compression_ratio": round(compression, 2),
        },
        "audit": {
            "stage_id": audit.stage_id,
            "node_id": audit.node_id,
            "cosine_similarity": round(audit.cosine_similarity, 6),
            "relative_l2_error": round(audit.relative_l2_error, 6),
            "passed": audit.passed,
            "slash_recommended": audit.slash_recommended,
            "reason": audit.reason,
        },
        "settlement": {
            "payouts": payouts,
            "slash_event": slash_event,
        },
        "chain_state": chain_state,
    }


def main() -> None:
    uvicorn.run(app, host="127.0.0.1", port=8787, log_level="warning")


if __name__ == "__main__":
    main()
