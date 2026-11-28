# Phase 2: Ethereum L2 Smart Contracts (`dapp-ai`)

Solidity (`0.8.24`) smart contracts implementing the coordination, staking, verification court, and probabilistic micropayment layers from [whitepaper.md](../whitepaper.md) (v0.2).

## Contracts
- `contracts/ShardToken.sol` — ERC-20 `SHARD` token with Burn-and-Mint Equilibrium (`mint` / `burn`)
- `contracts/ModelRegistry.sol` — Anchors canonical IPFS CIDv1 shard manifests and calibrated PoI tolerances (`tauCosBps`, `tauRelBps`)
- `contracts/StakingCourt.sol` — Worker & verifier collateral, Proof-of-Inference slashing (50% whistleblower bounty / 50% burn), and Seeded Forced-Error Traps to slash lazy verifiers
- `contracts/TicketBroker.sol` — Single-escrow Probabilistic Micropayments (24-hour withdrawal thaw + ECDSA-signed off-chain lottery tickets)

## Run Tests

```bash
cd contracts
npm install
npm test
```
