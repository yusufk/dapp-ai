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
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import tiktoken
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
PROTO_DIR = ROOT_DIR / "prototype"
DAPP_DIR = Path(__file__).resolve().parent
_default_shard_dir = (
    PROTO_DIR / "shards_qwen"
    if (PROTO_DIR / "shards_qwen" / "manifest.json").exists()
    else PROTO_DIR / "shards_gpt2"
)
SHARD_DIR = Path(os.environ.get("DAPP_SHARD_DIR", str(_default_shard_dir)))
WORKER_BASE_PORT = int(os.environ.get("DAPP_WORKER_BASE_PORT", "18300"))

if str(PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROTO_DIR))

from coordinator import PipelineCoordinator  # noqa: E402
from verifier import ProofOfInferenceVerifier  # noqa: E402

app = FastAPI(title="dapp-ai Local Full-Stack dApp")

_manifest = json.loads((SHARD_DIR / "manifest.json").read_text()) if (SHARD_DIR / "manifest.json").exists() else {}
_arch: str = _manifest.get("arch", "gpt2")
_model_id: str = _manifest.get("model_id", "openai-community/gpt2")
_gpt2_enc = tiktoken.get_encoding("gpt2") if _arch != "qwen2" else None
_qwen_tok = Tokenizer.from_file(str(SHARD_DIR / "tokenizer.json")) if _arch == "qwen2" else None
_verifier: ProofOfInferenceVerifier | None = None
_coord_honest: PipelineCoordinator | None = None
_coord_cheater: PipelineCoordinator | None = None
_nonce_lock = threading.Lock()
_ticket_nonce = 100
_stats_lock = threading.Lock()
_network_stats: Dict[str, Any] = {
    "started_at": time.time(),
    "total_prompts": 0,
    "total_tokens": 0,
    "total_audits": 0,
    "audits_passed": 0,
    "slashes_executed": 0,
    "avg_tps": 0.0,
    "recent_events": [],
}


class ChatRequest(BaseModel):
    prompt: str
    max_tokens: int = 48
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    use_cheater: bool = False


class OpenAIMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = _model_id
    messages: List[OpenAIMessage]
    max_tokens: int = 48
    temperature: float | None = 0.7
    top_p: float | None = 0.9
    repetition_penalty: float | None = 1.15


def _encode_chat(prompt: str) -> List[int]:
    if _arch == "qwen2" and _qwen_tok is not None:
        formatted = (
            "<|im_start|>system\n"
            "You are a concise, helpful AI assistant running on the dapp-ai decentralized sharded network."
            "<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        return list(_qwen_tok.encode(formatted).ids)
    assert _gpt2_enc is not None
    return _gpt2_enc.encode(prompt)


def _decode_tokens(token_ids: List[int]) -> str:
    if _arch == "qwen2" and _qwen_tok is not None:
        return _qwen_tok.decode(token_ids, skip_special_tokens=True)
    assert _gpt2_enc is not None
    return _gpt2_enc.decode(token_ids)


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


def _get_coordinator(use_cheater: bool) -> PipelineCoordinator:
    global _coord_honest, _coord_cheater
    if _coord_honest is None:
        _coord_honest = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: [f"http://127.0.0.1:{WORKER_BASE_PORT}"],
                1: [f"http://127.0.0.1:{WORKER_BASE_PORT + 1}"],
                2: [f"http://127.0.0.1:{WORKER_BASE_PORT + 2}"],
            },
            use_int8=True,
        )
    if use_cheater:
        if _coord_cheater is None:
            _coord_cheater = PipelineCoordinator(
                SHARD_DIR,
                stage_peers={
                    0: [f"http://127.0.0.1:{WORKER_BASE_PORT}"],
                    1: [f"http://127.0.0.1:{WORKER_BASE_PORT + 3}"],
                    2: [f"http://127.0.0.1:{WORKER_BASE_PORT + 2}"],
                },
                use_int8=True,
            )
            # Share the loaded EdgeModule weights to save ~1 GB RAM
            _coord_cheater.edge = _coord_honest.edge
        return _coord_cheater
    return _coord_honest


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (DAPP_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/network", response_class=HTMLResponse)
def network_explorer() -> str:
    return (DAPP_DIR / "network.html").read_text(encoding="utf-8")


@app.get("/api/network")
def get_network_telemetry() -> Dict[str, Any]:
    """Live PeerLLM-style network explorer telemetry combining worker health, inference stats, and on-chain state."""
    import urllib.request

    try:
        chain_state = _run_bridge("state")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    worker_ports = {
        "worker0": WORKER_BASE_PORT,
        "worker1": WORKER_BASE_PORT + 1,
        "worker2": WORKER_BASE_PORT + 2,
        "cheater1": WORKER_BASE_PORT + 3,
    }
    live_nodes = []
    online_count = 0
    latencies = []

    for wkey, port in worker_ports.items():
        w_chain = chain_state["workers"][wkey]
        t0 = time.perf_counter()
        online = False
        cheat_skip = 0
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.6) as r:
                h = json.loads(r.read().decode("utf-8"))
                online = h.get("status") == "ok"
                cheat_skip = int(h.get("cheat_skip_layers", 0))
        except Exception:
            online = False
        ping_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if online:
            online_count += 1
            latencies.append(ping_ms)

        live_nodes.append(
            {
                "workerKey": wkey,
                "nodeId": w_chain["nodeId"],
                "stage": w_chain["stage"],
                "port": port,
                "online": online,
                "activeOnChain": w_chain["active"],
                "stakeShard": w_chain["stakeShard"],
                "earnedShard": w_chain["balanceShard"],
                "latencyMs": ping_ms if online else None,
                "shardMb": round(
                    _manifest.get("stages", [{}])[w_chain["stage"]].get("size_bytes", 0) / 1e6, 1
                ),
                "cheatSkipLayers": cheat_skip,
                "ipfsCid": chain_state["model"]["stageCids"][w_chain["stage"]],
            }
        )

    with _stats_lock:
        snap = dict(_network_stats)
        snap["recent_events"] = list(_network_stats["recent_events"][-12:])[::-1]

    return {
        "uptimeSec": round(time.time() - snap["started_at"], 1),
        "nodesOnline": online_count,
        "nodesTotal": len(live_nodes),
        "avgLatencyMs": round(sum(latencies) / max(1, len(latencies)), 2),
        "metrics": snap,
        "model": chain_state["model"],
        "user": chain_state["user"],
        "verifier": chain_state["verifier"],
        "totalSupplyShard": chain_state["totalSupplyShard"],
        "nodes": live_nodes,
    }


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    try:
        return _run_bridge("state")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat")
def chat(req: ChatRequest) -> Dict[str, Any]:
    try:
        return _chat_impl(req)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=traceback.format_exc()) from exc


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """
    Server-Sent Events (SSE) endpoint streaming each token as it hops across
    Stage 0 -> Stage 1 -> Stage 2, followed by Residual-Delta PoI audit and
    live Ethereum L2 settlement.
    """
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    max_tokens = max(4, min(64, req.max_tokens))

    def event_gen():
        stage1_worker_key = "cheater1" if req.use_cheater else "worker1"
        coord = _get_coordinator(req.use_cheater)
        prompt_ids = _encode_chat(prompt)
        session_id = f"dapp-stream-{int(time.time() * 1000)}"
        t0 = time.perf_counter()

        stages_meta = [
            {
                "stage_id": s["stage_id"],
                "start_layer": s["start_layer"],
                "end_layer": s["end_layer"],
                "size_mb": round(s["size_bytes"] / 1e6, 1),
                "ipfs_cid": s["ipfs_cid"],
            }
            for s in _manifest.get("stages", [])
        ]
        yield f"data: {json.dumps({'type': 'start', 'model': _model_id, 'prompt_tokens': len(prompt_ids), 'stages': stages_meta, 'use_cheater': req.use_cheater})}\n\n"

        generated_ids: List[int] = []
        last_stats = None

        for step, tok_id, step_hops, stats in coord.generate_stream(
            session_id,
            prompt_ids,
            max_new_tokens=max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        ):
            generated_ids.append(tok_id)
            last_stats = stats
            tok_text = _decode_tokens([tok_id])
            full_text = (
                _decode_tokens(generated_ids).strip()
                if _arch == "qwen2"
                else _decode_tokens(prompt_ids + generated_ids)
            )
            yield f"data: {json.dumps({'type': 'token', 'step': step, 'token_id': tok_id, 'token_text': tok_text, 'full_text': full_text, 'hops': step_hops})}\n\n"

        elapsed = time.perf_counter() - t0
        actual_gen_tokens = max(1, len(generated_ids))

        # Residual-Delta PoI audit on Stage 1
        verifier = _get_verifier()
        assert last_stats is not None
        stage1_rec = [r for r in last_stats.audit_records if r.stage_id == 1][-1]
        audit = verifier.audit_hop(
            stage_id=1,
            node_id=stage1_rec.node_id,
            x_in_full_history=stage1_rec.x_in_history,
            reported_y_payload=stage1_rec.y_payload,
            step_slice_len=stage1_rec.step_slice_len,
        )

        payouts = []
        slash_event = None
        for wkey in ("worker0", "worker2"):
            payouts.append(_run_bridge("pay", wkey, "1.0", str(_next_nonce())))
        if audit.passed:
            payouts.append(_run_bridge("pay", stage1_worker_key, "1.0", str(_next_nonce())))
        else:
            slash_event = _run_bridge("slash", stage1_worker_key)

        chain_state = _run_bridge("state")
        compression = last_stats.uncompressed_fp32_bytes / max(1, last_stats.total_wire_bytes)
        tps = round(actual_gen_tokens / max(1e-6, elapsed), 1)

        with _stats_lock:
            _network_stats["total_prompts"] += 1
            _network_stats["total_tokens"] += actual_gen_tokens
            _network_stats["total_audits"] += 1
            if audit.passed:
                _network_stats["audits_passed"] += 1
            elif slash_event and slash_event.get("ok"):
                _network_stats["slashes_executed"] += 1
            n = _network_stats["total_prompts"]
            _network_stats["avg_tps"] = round(
                ((_network_stats["avg_tps"] * (n - 1)) + tps) / n, 1
            )
            _network_stats["recent_events"].append(
                {
                    "ts": int(time.time()),
                    "promptPreview": prompt[:48],
                    "tokens": actual_gen_tokens,
                    "tps": tps,
                    "stage1Node": audit.node_id,
                    "poiPassed": audit.passed,
                    "relL2": round(audit.relative_l2_error, 4),
                    "payoutTxs": len(payouts),
                    "slashed": bool(slash_event and slash_event.get("ok")),
                }
            )

        done_payload = {
            "type": "done",
            "metrics": {
                "generated_tokens": actual_gen_tokens,
                "elapsed_sec": round(elapsed, 2),
                "tokens_per_sec": tps,
                "wire_bytes_int8": last_stats.total_wire_bytes,
                "wire_bytes_fp32": last_stats.uncompressed_fp32_bytes,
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
        yield f"data: {json.dumps(done_payload)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


def _chat_impl(req: ChatRequest) -> Dict[str, Any]:
    prompt = req.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    max_tokens = max(4, min(64, req.max_tokens))

    stage1_worker_key = "cheater1" if req.use_cheater else "worker1"
    coord = _get_coordinator(req.use_cheater)

    prompt_ids = _encode_chat(prompt)
    session_id = f"dapp-{int(time.time() * 1000)}"

    t0 = time.perf_counter()
    out_ids, stats = coord.generate(
        session_id,
        prompt_ids,
        max_new_tokens=max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )
    elapsed = time.perf_counter() - t0
    generated_ids = out_ids[len(prompt_ids) :]
    completion_text = _decode_tokens(generated_ids).strip()
    full_text = completion_text if _arch == "qwen2" else _decode_tokens(out_ids)
    actual_gen_tokens = max(1, len(generated_ids))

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
    tps = round(actual_gen_tokens / max(1e-6, elapsed), 1)

    with _stats_lock:
        _network_stats["total_prompts"] += 1
        _network_stats["total_tokens"] += actual_gen_tokens
        _network_stats["total_audits"] += 1
        if audit.passed:
            _network_stats["audits_passed"] += 1
        elif slash_event and slash_event.get("ok"):
            _network_stats["slashes_executed"] += 1
        n = _network_stats["total_prompts"]
        _network_stats["avg_tps"] = round(
            ((_network_stats["avg_tps"] * (n - 1)) + tps) / n, 1
        )
        _network_stats["recent_events"].append(
            {
                "ts": int(time.time()),
                "promptPreview": prompt[:48],
                "tokens": max_tokens,
                "tps": tps,
                "stage1Node": audit.node_id,
                "poiPassed": audit.passed,
                "relL2": round(audit.relative_l2_error, 4),
                "payoutTxs": len(payouts),
                "slashed": bool(slash_event and slash_event.get("ok")),
            }
        )

    return {
        "prompt": prompt,
        "completion": completion_text,
        "full_text": full_text,
        "metrics": {
            "generated_tokens": actual_gen_tokens,
            "elapsed_sec": round(elapsed, 2),
            "tokens_per_sec": tps,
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


@app.get("/v1/models")
def openai_list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": _model_id,
                "object": "model",
                "created": 1732800000,
                "owned_by": "dapp-ai-swarm",
            }
        ],
    }


@app.post("/v1/chat/completions")
def openai_chat_completions(req: OpenAIChatRequest) -> Dict[str, Any]:
    """
    Drop-in OpenAI-compatible `/v1/chat/completions` endpoint backed by the
    3-node sharded LLM swarm, Residual-Delta PoI, and live TicketBroker payouts.
    """
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")
    prompt = "\n".join(m.content.strip() for m in req.messages if m.content.strip())
    result = chat(
        ChatRequest(
            prompt=prompt,
            max_tokens=req.max_tokens,
            temperature=0.7 if req.temperature is None else req.temperature,
            top_p=0.9 if req.top_p is None else req.top_p,
            repetition_penalty=1.15 if req.repetition_penalty is None else req.repetition_penalty,
            use_cheater=False,
        )
    )
    prompt_tokens = len(_encode_chat(prompt))
    completion_tokens = result["metrics"]["generated_tokens"]
    return {
        "id": f"chatcmpl-dappai-{int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["completion"],
                },
                "finish_reason": "length",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "dapp_ai": {
            "metrics": result["metrics"],
            "audit": result["audit"],
            "tx_hashes": [p["txHash"] for p in result["settlement"]["payouts"]],
        },
    }


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8787)
    args = p.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
