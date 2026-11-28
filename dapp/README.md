# Phase 3: Full-Stack Local dApp (`dapp/`)

Wires the **3-node pretrained GPT-2 sharded swarm** directly to a **live local Ethereum Hardhat node** and an interactive **Web Chat UI**.

## Run Locally

```bash
# Interactive Web Chat UI at http://127.0.0.1:8787
python3 dapp/run_dapp.py

# Automated full-stack end-to-end smoke test
python3 dapp/run_dapp.py --smoke-test
```

## What Happens on Every Prompt
1. The prompt runs across 3 independent GPT-2 shard processes (`Stage 0 -> Stage 1 -> Stage 2`) using 3.99× INT8 wire compression.
2. The Residual-Delta Proof-of-Inference verifier audits Stage 1 against the canonical IPFS CIDv1 weights.
3. **Honest execution:** All 3 nodes redeem live on-chain **Probabilistic Micropayment** tickets against the user's `TicketBroker` escrow vault on Ethereum.
4. **Cheater toggle enabled:** Stage 1 skips 2 Transformer layers → Residual-Delta PoI detects the fraud (`rel_l2 > 0.20`) and triggers a live on-chain `StakingCourt.slashWorker()` transaction, burning 50% of the cheater's stake and paying 50% (100 `SHARD`) to the honest verifier!
