/**
 * Local Hardhat deployment script for Phase 3 Full-Stack dApp.
 *
 * Deploys:
 *  - ShardToken (SHARD)
 *  - ModelRegistry (registers real pretrained GPT-2 IPFS CIDv1 manifest)
 *  - StakingCourt (stakes 3 honest workers, 1 cheating worker, and 1 verifier)
 *  - TicketBroker (funds user's single-escrow vault with 500 SHARD)
 *
 * Writes `dapp/deployment.json` for `dapp/chain_bridge.js` and `dapp/server.py`.
 */

const fs = require("fs");
const path = require("path");
const { ethers } = require(path.resolve(__dirname, "../contracts/node_modules/hardhat"));

async function main() {
  const [dao, user, worker0, worker1, worker2, cheater1, verifier] = await ethers.getSigners();

  // Load active model IPFS manifest (Qwen2.5-0.5B-Instruct by default if sharded, else GPT-2)
  const shardDirEnv = process.env.DAPP_SHARD_DIR;
  const qwenManifest = path.resolve(__dirname, "../prototype/shards_qwen/manifest.json");
  const gpt2Manifest = path.resolve(__dirname, "../prototype/shards_gpt2/manifest.json");
  const manifestPath = shardDirEnv
    ? path.resolve(shardDirEnv, "manifest.json")
    : fs.existsSync(qwenManifest)
      ? qwenManifest
      : gpt2Manifest;

  let modelName = "openai-community/gpt2";
  let licenseId = "MIT";
  let edgeCid = "bafybeiedgeplaceholder";
  let stageCids = ["bafybeistage0", "bafybeistage1", "bafybeistage2"];
  if (fs.existsSync(manifestPath)) {
    const m = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    modelName = m.model_id;
    licenseId = m.license_id || "MIT";
    edgeCid = m.edge.ipfs_cid;
    stageCids = m.stages.map((s) => s.ipfs_cid);
  }

  const ShardToken = await ethers.getContractFactory("ShardToken");
  const token = await ShardToken.deploy(ethers.parseEther("1000000"));
  await token.waitForDeployment();

  const ModelRegistry = await ethers.getContractFactory("ModelRegistry");
  const registry = await ModelRegistry.deploy();
  await registry.waitForDeployment();

  const StakingCourt = await ethers.getContractFactory("StakingCourt");
  const court = await StakingCourt.deploy(await token.getAddress());
  await court.waitForDeployment();

  const TicketBroker = await ethers.getContractFactory("TicketBroker");
  const broker = await TicketBroker.deploy(await token.getAddress());
  await broker.waitForDeployment();

  // Register active model manifest on-chain (tau_cos=500 bps = 0.05, tau_rel=2000 bps = 0.20)
  const regTx = await registry.registerModel(modelName, licenseId, edgeCid, stageCids, 500, 2000);
  await regTx.wait();
  const modelId = await registry.modelIds(0);

  // Fund participants
  const fundAmt = ethers.parseEther("500");
  for (const acct of [user, worker0, worker1, worker2, cheater1, verifier]) {
    await (await token.transfer(acct.address, fundAmt)).wait();
  }

  // Stake 3 honest workers, 1 cheating Stage-1 worker, and 1 PoI verifier
  const stakeAmt = ethers.parseEther("200");
  const courtAddr = await court.getAddress();
  for (const [acct, stageId] of [
    [worker0, 0],
    [worker1, 1],
    [worker2, 2],
    [cheater1, 1],
  ]) {
    await (await token.connect(acct).approve(courtAddr, stakeAmt)).wait();
    await (await court.connect(acct).stakeAsWorker(modelId, stageId, stakeAmt)).wait();
  }
  await (await token.connect(verifier).approve(courtAddr, stakeAmt)).wait();
  await (await court.connect(verifier).stakeAsVerifier(stakeAmt)).wait();

  // User deposits 200 SHARD into TicketBroker single-escrow vault
  const escrowAmt = ethers.parseEther("200");
  await (await token.connect(user).approve(await broker.getAddress(), escrowAmt)).wait();
  await (await broker.connect(user).deposit(escrowAmt)).wait();

  const nodePrefix = modelName.toLowerCase().includes("qwen") ? "qwen" : "gpt2";
  const deployment = {
    rpcUrl: "http://127.0.0.1:8545",
    modelId,
    modelName,
    edgeCid,
    stageCids,
    contracts: {
      ShardToken: await token.getAddress(),
      ModelRegistry: await registry.getAddress(),
      StakingCourt: courtAddr,
      TicketBroker: await broker.getAddress(),
    },
    accounts: {
      dao: { address: dao.address, index: 0 },
      user: { address: user.address, index: 1 },
      worker0: { address: worker0.address, index: 2, stage: 0, nodeId: `${nodePrefix}-node-0` },
      worker1: { address: worker1.address, index: 3, stage: 1, nodeId: `${nodePrefix}-node-1` },
      worker2: { address: worker2.address, index: 4, stage: 2, nodeId: `${nodePrefix}-node-2` },
      cheater1: { address: cheater1.address, index: 5, stage: 1, nodeId: `${nodePrefix}-node-1-cheater` },
      verifier: { address: verifier.address, index: 6 },
    },
  };

  const outPath = path.resolve(__dirname, "deployment.json");
  fs.writeFileSync(outPath, JSON.stringify(deployment, null, 2));
  console.log(`Deployed dapp-ai contracts to local Hardhat node -> ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
