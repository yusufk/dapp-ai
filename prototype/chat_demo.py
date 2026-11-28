"""
Real Pretrained GPT-2 Distributed Inference Demo.

Splits OpenAI's pretrained GPT-2 (124M) across 3 independent HTTP worker
processes, streams real English text over INT8-compressed pipeline activations,
and runs Proof-of-Inference verification against both an honest node and a
cheating layer-skipping node.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List

import tiktoken
import torch

from coordinator import PipelineCoordinator, PipelineStats
from shard_gpt2 import shard_pretrained_gpt2
from verifier import ProofOfInferenceVerifier

PROTO_DIR = Path(__file__).parent
SHARD_DIR = PROTO_DIR / "shards_gpt2"


def wait_for_health(url: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Worker at {url} failed to start")


def start_worker(stage: int, port: int, node_id: str, cheat_skip: int = 0) -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(PROTO_DIR / "worker.py"),
        "--shards",
        str(SHARD_DIR),
        "--stage",
        str(stage),
        "--port",
        str(port),
        "--node-id",
        node_id,
        "--cheat-skip",
        str(cheat_skip),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real English text generation on 3 sharded GPT-2 nodes")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Decentralized artificial intelligence allows ordinary people to",
    )
    parser.add_argument("--tokens", type=int, default=24)
    args = parser.parse_args()

    if not (SHARD_DIR / "manifest.json").exists():
        shard_pretrained_gpt2(SHARD_DIR, num_stages=3)

    manifest = json.loads((SHARD_DIR / "manifest.json").read_text())
    enc = tiktoken.get_encoding("gpt2")

    print("=" * 72)
    print(f"Real Pretrained LLM Swarm Demo: {manifest['model_id']} (3 Sharded Nodes)")
    print("=" * 72)
    for s in manifest["stages"]:
        print(
            f"  Stage {s['stage_id']} [L{s['start_layer']}-L{s['end_layer']-1}] "
            f"{s['size_bytes']/1e6:.1f} MB  CID={s['ipfs_cid']}"
        )

    procs: List[subprocess.Popen] = []
    try:
        procs.append(start_worker(0, 18200, "gpt2-node-0"))
        procs.append(start_worker(1, 18201, "gpt2-node-1"))
        procs.append(start_worker(2, 18202, "gpt2-node-2"))
        procs.append(start_worker(1, 18203, "gpt2-node-1-cheater", cheat_skip=2))

        for port in (18200, 18201, 18202, 18203):
            wait_for_health(f"http://127.0.0.1:{port}")

        prompt_ids = enc.encode(args.prompt)
        coord = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18200"],
                1: ["http://127.0.0.1:18201"],
                2: ["http://127.0.0.1:18202"],
            },
            use_int8=True,
        )

        print(f"\nPrompt: \"{args.prompt}\"")
        t0 = time.perf_counter()
        out_ids, stats = coord.generate_greedy("gpt2-live", prompt_ids, max_new_tokens=args.tokens)
        elapsed = time.perf_counter() - t0
        generated_text = enc.decode(out_ids)
        ratio = stats.uncompressed_fp32_bytes / max(1, stats.total_wire_bytes)

        print(f"\nDistributed Output ({args.tokens} tokens in {elapsed:.2f}s = {args.tokens/elapsed:.1f} tok/s):")
        print(f"  >>> {generated_text}")
        print(
            f"\nWire traffic: {stats.total_wire_bytes:,} B (INT8) vs "
            f"{stats.uncompressed_fp32_bytes:,} B (FP32) -> {ratio:.2f}x compression"
        )

        # Proof-of-Inference audit on real GPT-2 hidden states
        verifier = ProofOfInferenceVerifier(SHARD_DIR)
        honest_rec = [r for r in stats.audit_records if r.stage_id == 1][-1]
        honest_res = verifier.audit_hop(
            stage_id=1,
            node_id=honest_rec.node_id,
            x_in_full_history=honest_rec.x_in_history,
            reported_y_payload=honest_rec.y_payload,
            step_slice_len=honest_rec.step_slice_len,
        )

        # Now send the prompt through the cheating Stage 1 node
        coord_cheat = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18200"],
                1: ["http://127.0.0.1:18203"],
                2: ["http://127.0.0.1:18202"],
            },
            use_int8=True,
        )
        cheat_stats = PipelineStats()
        _ = coord_cheat.forward_tokens("gpt2-cheat", torch.tensor([prompt_ids], dtype=torch.long), stats=cheat_stats)
        cheat_rec = [r for r in cheat_stats.audit_records if r.stage_id == 1][0]
        cheat_res = verifier.audit_hop(
            stage_id=1,
            node_id=cheat_rec.node_id,
            x_in_full_history=cheat_rec.x_in_history,
            reported_y_payload=cheat_rec.y_payload,
            step_slice_len=cheat_rec.step_slice_len,
        )

        print("\nProof-of-Inference Audit on Real Pretrained GPT-2:")
        print(
            f"  Honest  ({honest_res.node_id}): cos={honest_res.cosine_similarity:.6f}, "
            f"rel_l2={honest_res.relative_l2_error:.6f} -> passed={honest_res.passed}"
        )
        print(
            f"  Cheater ({cheat_res.node_id}): cos={cheat_res.cosine_similarity:.6f}, "
            f"rel_l2={cheat_res.relative_l2_error:.6f} -> SLASH={cheat_res.slash_recommended}"
        )
        assert honest_res.passed, "Honest GPT-2 node failed PoI!"
        assert cheat_res.slash_recommended, "Cheating GPT-2 node escaped PoI!"
        print("  PASS: Real GPT-2 distributed English generation & PoI verified!")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
