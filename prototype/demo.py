"""
End-to-End Phase 1 Prototype Demo & Verification Suite.

Proves 4 core architectural claims from Whitepaper v0.2 using real independent
worker processes over HTTP/JSON:
  1. Sharded 3-Node Pipeline Inference with INT8 Activations == Monolithic Reference
  2. Mid-Generation Worker Crash + Boundary Replay KV-Cache Failover
  3. Atomic Distributed KV-Cache Rollback (Speculative Decoding Ready)
  4. Tolerance-Bounded Proof-of-Inference (PoI) Catching a Cheating Node + Seeded Trap
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List

import torch
from safetensors.torch import load_file

from coordinator import PipelineCoordinator, PipelineStats
from model import FullTransformer, ModelConfig
from quant import pack_tensor
from sharder import shard_model
from verifier import ProofOfInferenceVerifier

PROTO_DIR = Path(__file__).parent
SHARD_DIR = PROTO_DIR / "shards"


def wait_for_health(url: str, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Worker at {url} failed to become healthy within {timeout}s")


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


@torch.no_grad()
def run_monolithic_reference(prompt_ids: List[int], max_new_tokens: int) -> List[int]:
    manifest = json.loads((SHARD_DIR / "manifest.json").read_text())
    config = ModelConfig.from_dict(manifest["config"])
    model = FullTransformer(config)
    model.load_state_dict(load_file(str(SHARD_DIR / "reference_full.safetensors")))
    model.eval()

    tokens = list(prompt_ids)
    logits, past_kvs = model(torch.tensor([prompt_ids], dtype=torch.long), past_kvs=None)
    next_tok = int(torch.argmax(logits[0, -1]).item())
    tokens.append(next_tok)
    for _ in range(1, max_new_tokens):
        logits, past_kvs = model(torch.tensor([[next_tok]], dtype=torch.long), past_kvs=past_kvs)
        next_tok = int(torch.argmax(logits[0, -1]).item())
        tokens.append(next_tok)
    return tokens


def main() -> None:
    print("=" * 72)
    print("dapp-ai Phase 1 Prototype: Sharded LLM Swarm + Proof-of-Inference")
    print("=" * 72)

    print("\n[0] Sharding 12-layer Transformer into 3 IPFS-hashed stages...")
    manifest = shard_model(SHARD_DIR, num_stages=3, seed=42)
    for s in manifest["stages"]:
        print(
            f"    Stage {s['stage_id']} [L{s['start_layer']}-L{s['end_layer']-1}] "
            f"size={s['size_bytes']/1e6:.2f} MB  CID={s['ipfs_cid'][:28]}..."
        )

    procs: List[subprocess.Popen] = []
    try:
        # Spawn 5 independent worker processes:
        #   Stage 0: node-s0 (18100)
        #   Stage 1: node-s1-primary (18101), node-s1-backup (18102), node-s1-cheater (18104)
        #   Stage 2: node-s2 (18103)
        p_s0 = start_worker(0, 18100, "node-s0")
        p_s1_primary = start_worker(1, 18101, "node-s1-primary")
        p_s1_backup = start_worker(1, 18102, "node-s1-backup")
        p_s2 = start_worker(2, 18103, "node-s2")
        p_s1_cheat = start_worker(1, 18104, "node-s1-cheater", cheat_skip=2)
        procs.extend([p_s0, p_s1_primary, p_s1_backup, p_s2, p_s1_cheat])

        for port in (18100, 18101, 18102, 18103, 18104):
            info = wait_for_health(f"http://127.0.0.1:{port}")
            print(f"    Started {info['node_id']:<16} stage={info['stage_id']} cheat_skip={info['cheat_skip_layers']}")

        prompt_ids = [12, 47, 105, 8, 333, 91, 204, 17]
        gen_len = 8

        # ------------------------------------------------------------------
        # TEST 1: Distributed Sharded Equivalence + INT8 Wire Compression
        # ------------------------------------------------------------------
        print("\n[TEST 1] 3-Node Sharded Pipeline (INT8 Wire) vs Monolithic Reference")
        ref_tokens = run_monolithic_reference(prompt_ids, gen_len)

        coord = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18100"],
                1: ["http://127.0.0.1:18101", "http://127.0.0.1:18102"],
                2: ["http://127.0.0.1:18103"],
            },
            use_int8=True,
        )
        dist_tokens, stats1 = coord.generate_greedy("sess-honest", prompt_ids, gen_len)
        ratio = stats1.uncompressed_fp32_bytes / max(1, stats1.total_wire_bytes)
        print(f"    Reference tokens:   {ref_tokens}")
        print(f"    Distributed tokens: {dist_tokens}")
        print(
            f"    Wire traffic: {stats1.total_wire_bytes:,} B (INT8) vs "
            f"{stats1.uncompressed_fp32_bytes:,} B (FP32) -> {ratio:.2f}x compression"
        )
        assert dist_tokens == ref_tokens, "Distributed INT8 tokens diverged from monolithic reference!"
        print("    PASS: 100% token-exact match with monolithic model!")

        # ------------------------------------------------------------------
        # TEST 2: Mid-Generation Worker Crash + Boundary Replay Failover
        # ------------------------------------------------------------------
        print("\n[TEST 2] Mid-Stream Crash of Stage 1 Primary -> Backup KV Re-hydration")
        coord_fail = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18100"],
                1: ["http://127.0.0.1:18101", "http://127.0.0.1:18102"],
                2: ["http://127.0.0.1:18103"],
            },
            use_int8=True,
        )

        def kill_primary_midway(step: int) -> None:
            if step == 4:
                print("    >>> KILLING node-s1-primary mid-generation (at step 4)!")
                p_s1_primary.terminate()
                p_s1_primary.wait(timeout=3)

        fail_tokens, stats2 = coord_fail.generate_greedy(
            "sess-failover", prompt_ids, gen_len, on_step=kill_primary_midway
        )
        print(f"    Post-failover tokens: {fail_tokens}")
        print(f"    Failovers handled: {stats2.failovers}, KV re-hydration time: {stats2.rehydration_ms:.1f} ms")
        assert stats2.failovers == 1, "Expected exactly 1 failover!"
        assert fail_tokens == ref_tokens, "Failover generation diverged from reference!"
        print("    PASS: Seamless mid-stream failover with exact token equivalence!")

        # ------------------------------------------------------------------
        # TEST 3: Atomic KV-Cache Truncation (Speculative Decoding Rollback)
        # ------------------------------------------------------------------
        print("\n[TEST 3] Atomic Distributed KV-Cache Rollback (Speculative Rejection)")
        coord_spec = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18100"],
                1: ["http://127.0.0.1:18102"],
                2: ["http://127.0.0.1:18103"],
            },
            use_int8=False,
        )
        # Prefill prompt, then speculatively append 3 wrong draft tokens, then roll back
        base_logits = coord_spec.forward_tokens("sess-spec", torch.tensor([prompt_ids], dtype=torch.long))
        _ = coord_spec.forward_tokens("sess-spec", torch.tensor([[999, 888, 777]], dtype=torch.long))
        coord_spec.truncate_session("sess-spec", new_len=len(prompt_ids))
        next_tok = int(torch.argmax(base_logits[0, -1]).item())
        after_rollback_logits = coord_spec.forward_tokens("sess-spec", torch.tensor([[next_tok]], dtype=torch.long))
        predicted_after_rollback = int(torch.argmax(after_rollback_logits[0, -1]).item())
        assert predicted_after_rollback == ref_tokens[len(prompt_ids) + 1]
        print(
            f"    PASS: KV rollback restored exact state (next token={predicted_after_rollback}, "
            f"expected={ref_tokens[len(prompt_ids) + 1]})"
        )

        # ------------------------------------------------------------------
        # TEST 4: Proof-of-Inference (PoI) Fraud Detection + Seeded Trap
        # ------------------------------------------------------------------
        print("\n[TEST 4] Proof-of-Inference: Honest Node vs Cheating Node + Seeded Trap")
        verifier = ProofOfInferenceVerifier(SHARD_DIR)

        # 4a. Audit an honest Stage 1 hop from Test 1
        honest_rec = [r for r in stats1.audit_records if r.stage_id == 1][-1]
        honest_audit = verifier.audit_hop(
            stage_id=honest_rec.stage_id,
            node_id=honest_rec.node_id,
            x_in_full_history=honest_rec.x_in_history,
            reported_y_payload=honest_rec.y_payload,
            step_slice_len=honest_rec.step_slice_len,
        )
        print(
            f"    Honest audit  ({honest_audit.node_id}): "
            f"cos={honest_audit.cosine_similarity:.6f}, rel_l2={honest_audit.relative_l2_error:.6f} "
            f"-> passed={honest_audit.passed}"
        )
        assert honest_audit.passed, "Honest node was falsely slashed!"

        # 4b. Route a session through node-s1-cheater (skips 2 of 4 layers)
        coord_cheat = PipelineCoordinator(
            SHARD_DIR,
            stage_peers={
                0: ["http://127.0.0.1:18100"],
                1: ["http://127.0.0.1:18104"],  # Cheating worker!
                2: ["http://127.0.0.1:18103"],
            },
            use_int8=True,
        )
        cheat_stats = PipelineStats()
        _ = coord_cheat.forward_tokens(
            "sess-cheat", torch.tensor([prompt_ids], dtype=torch.long), stats=cheat_stats
        )
        cheat_rec = [r for r in cheat_stats.audit_records if r.stage_id == 1][0]
        cheat_audit = verifier.audit_hop(
            stage_id=cheat_rec.stage_id,
            node_id=cheat_rec.node_id,
            x_in_full_history=cheat_rec.x_in_history,
            reported_y_payload=cheat_rec.y_payload,
            step_slice_len=cheat_rec.step_slice_len,
        )
        print(
            f"    Cheater audit ({cheat_audit.node_id}): "
            f"cos={cheat_audit.cosine_similarity:.6f}, rel_l2={cheat_audit.relative_l2_error:.6f} "
            f"-> SLASH={cheat_audit.slash_recommended}"
        )
        assert cheat_audit.slash_recommended, "Cheating node escaped detection!"

        # 4c. Seeded Forced-Error Trap (catches lazy verifiers)
        trap_y = verifier.generate_seeded_trap(1, honest_rec.x_in_history, honest_rec.step_slice_len)
        trap_audit = verifier.audit_hop(
            stage_id=1,
            node_id="seeded-trap",
            x_in_full_history=honest_rec.x_in_history,
            reported_y_payload=pack_tensor(trap_y, use_int8=True),
            step_slice_len=honest_rec.step_slice_len,
        )
        assert trap_audit.slash_recommended, "Verifier failed to catch seeded forced-error trap!"
        separation = cheat_audit.relative_l2_error / max(1e-9, honest_audit.relative_l2_error)
        print(
            f"    Seeded trap caught cleanly (rel_l2={trap_audit.relative_l2_error:.4f}). "
            f"Honest vs. Fraud separation margin: {separation:.1f}x!"
        )
        print("    PASS: Proof-of-Inference cleanly separates honest INT8 drift from layer-skipping fraud!")

        print("\n" + "=" * 72)
        print("ALL 4 PHASE-1 PROTOTYPE TESTS PASSED!")
        print("=" * 72)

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
