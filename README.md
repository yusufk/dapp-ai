# Democratizing AI Ownership: Distributed LLM Hosting dApp (`dapp-ai`)

**Project Site:** https://yusufk.github.io/dapp-ai/  
**Whitepaper (v0.2):** [whitepaper.md](./whitepaper.md)

A research whitepaper and working end-to-end prototype for a decentralized application (dApp) enabling community-hosted, community-owned Large Language Models (LLMs), complete with a drop-in OpenAI-compatible `/v1/chat/completions` API.

![dapp-ai Live Sharded LLM Pipeline Visualizer](./docs/screenshot.png)

## Progress & Roadmap

| Phase | Milestone | Status | Details |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Research & Whitepaper (v0.2) | **Done** | [whitepaper.md](./whitepaper.md) — Prior art analysis, pipeline sharding, INT8 quantization, KV-cache failover, speculative rollback, Residual-Delta Proof-of-Inference, probabilistic micropayments, and unit economics. |
| **Phase 1** | Distributed Sharded LLM Engine | **Done** | [prototype/](./prototype/README.md) — 3-node HTTP pipeline with real IPFS CIDv1 shards, 3.98× INT8 wire compression, mid-stream crash failover (17.9 ms KV re-hydration), atomic KV rollback, and Residual-Delta PoI (32× separation margin). |
| **Phase 1.5** | Real Pretrained GPT-2 Swarm | **Done** | [prototype/chat_demo.py](./prototype/chat_demo.py) — Pretrained `openai-community/gpt2` (124M) split across 3 × 113.4 MB IPFS CIDv1 shards running at 10.3 tok/s on CPU with live Residual-Delta fraud slashing. |
| **Phase 2** | Ethereum L2 Smart Contracts | **Done** | [contracts/](./contracts/README.md) — `ShardToken`, `ModelRegistry`, `StakingCourt` (slashing + Seeded Forced-Error Traps), and `TicketBroker` (probabilistic micropayments), 4/4 Hardhat tests passing. |
| **Phase 3** | Full-Stack Local dApp | **Done** | [dapp/](./dapp/README.md) — Live Web Chat UI wired to the 3-node GPT-2 swarm and a local Ethereum Hardhat node, triggering real on-chain `TicketBroker` payouts and `StakingCourt` slashing per prompt. |

## Repository Structure

| Component | Path | Description |
| :--- | :--- | :--- |
| **Whitepaper (v0.2)** | [whitepaper.md](./whitepaper.md) | Full systems & cryptoeconomics paper |
| **Phase 1: Sharded LLM Swarm** | [prototype/](./prototype/README.md) | Python/PyTorch sharded inference engine, IPFS CIDv1 sharder, and pretrained GPT-2 demo |
| **Phase 2: Ethereum L2 Contracts** | [contracts/](./contracts/README.md) | Solidity `0.8.24` contracts and Hardhat test suite |
| **Phase 3: Full-Stack dApp** | [dapp/](./dapp/) | Local Hardhat bridge, FastAPI swarm server, and interactive Web Chat UI |

## Quick Start

```bash
# 1. Run Phase 1 synthetic 4-scenario verification suite (sharding, failover, KV rollback, PoI)
python3 prototype/demo.py

# 2. Run real pretrained GPT-2 English generation across 3 independent sharded worker nodes
python3 prototype/chat_demo.py --prompt "Decentralized artificial intelligence allows ordinary people to"

# 3. Compile and test Phase 2 Ethereum L2 smart contracts
cd contracts && npm install && npm test

# 4. Launch the full-stack local dApp (Hardhat EVM + 3-node GPT-2 swarm + Web Chat UI on :8787)
python3 dapp/run_dapp.py
```

## Author

**Yusuf Kaka**

## License

This work is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](./LICENSE). You are free to share and adapt this material for any purpose, provided you give appropriate credit to the author.
