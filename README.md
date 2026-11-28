# Democratizing AI Ownership: Distributed LLM Hosting dApp (`dapp-ai`)

A research whitepaper and working end-to-end prototype for a decentralized application (dApp) enabling community-hosted, community-owned Large Language Models (LLMs).

## Repository Structure

| Component | Path | Description |
| :--- | :--- | :--- |
| **Whitepaper (v0.2)** | [whitepaper.md](./whitepaper.md) | Full systems & cryptoeconomics paper: prior art, pipeline sharding, INT8 activation quantization, KV-cache failover, speculative rollback, Residual-Delta Proof-of-Inference, probabilistic micropayments, and unit economics. |
| **Phase 1: Sharded LLM Swarm** | [prototype/](./prototype/README.md) | Runnable Python/PyTorch sharded inference engine with real IPFS CIDv1 weight hashing, 3.99× INT8 wire compression, mid-stream crash failover, atomic KV rollback, Residual-Delta PoI verification, and a live 3-node pretrained **GPT-2** English generation demo (`prototype/chat_demo.py`). |
| **Phase 2: Ethereum L2 Contracts** | [contracts/](./contracts/README.md) | Solidity (`0.8.24`) + Hardhat suite implementing `ShardToken` (ERC-20 BME), `ModelRegistry` (IPFS CID manifests), `StakingCourt` (PoI slashing + Seeded Forced-Error Traps), and `TicketBroker` (single-escrow probabilistic micropayments). |

## Quick Start

```bash
# 1. Run Phase 1 synthetic 4-scenario verification suite (sharding, failover, KV rollback, PoI)
python3 prototype/demo.py

# 2. Run real pretrained GPT-2 English generation across 3 independent sharded worker nodes
python3 prototype/chat_demo.py --prompt "Decentralized artificial intelligence allows ordinary people to"

# 3. Compile and test Phase 2 Ethereum L2 smart contracts
cd contracts && npm install && npm test
```

## Author

**Yusuf Kaka**

## License

This work is licensed under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](./LICENSE). You are free to share and adapt this material for any purpose, provided you give appropriate credit to the author.
