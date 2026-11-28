# Phase 1 Prototype: Distributed Sharded LLM Engine & Proof-of-Inference

A runnable local prototype implementing the core systems architecture from [whitepaper.md](../whitepaper.md) (v0.2) using PyTorch, `safetensors`, IPFS CID hashing, and independent HTTP worker processes.

## What It Demonstrates

| Component | File | Whitepaper v0.2 Section |
| :--- | :--- | :--- |
| Shardable causal Transformer + KV cache | `model.py` | Section 4.1 |
| Per-token dynamic INT8 activation compression | `quant.py` | Section 4.2 |
| IPFS CIDv1 content addressing (`ipfs add --only-hash`) | `ipfs_utils.py` | Section 2.3 |
| Model sharder & `manifest.json` generator | `sharder.py` | Section 2.3 / 5 |
| Standalone shard worker (`--cheat-skip` attacker mode, `/kv_truncate`, signed hop receipts) | `worker.py` | Section 4.5, 4.6, 6.2 |
| Pipeline coordinator + Rolling Boundary Replay failover | `coordinator.py` | Section 4.5, 5 |
| Tolerance-bounded Proof-of-Inference verifier + Seeded Traps | `verifier.py` | Section 6.3, 6.5 |
| Automated 4-scenario end-to-end test suite | `demo.py` | All Phase 1 milestones |

## Quick Start

```bash
python3 prototype/demo.py
```

This single command:
1. Splits a 12-layer Transformer into 3 `.safetensors` shards + edge module and hashes each shard into an IPFS CID.
2. Spawns 5 independent worker processes (Stage 0, Stage 1 Primary, Stage 1 Backup, Stage 2, and a Stage 1 Cheating Node).
3. Verifies **100% token-exact equivalence** between INT8-compressed 3-node distributed inference and the monolithic reference model.
4. Kills Stage 1 Primary **mid-generation** and proves **seamless failover + KV-cache re-hydration** onto Stage 1 Backup.
5. Verifies **atomic distributed KV-cache rollback** (speculative decoding rejection).
6. Proves **Proof-of-Inference** passes honest INT8 nodes while slashing a layer-skipping cheater and catching seeded forced-error traps.
