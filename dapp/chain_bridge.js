/**
 * Lightweight Ethereum JSON-RPC bridge for `dapp/server.py`.
 * Reuses `ethers` v6 from `../contracts/node_modules`.
 *
 * Commands:
 *   node dapp/chain_bridge.js state
 *   node dapp/chain_bridge.js pay <workerKey> <faceValueShard> <nonce>
 *   node dapp/chain_bridge.js slash <workerKey>
 */

const fs = require("fs");
const path = require("path");
const { ethers } = require(path.resolve(__dirname, "../contracts/node_modules/ethers"));

const DEPLOY_PATH = path.resolve(__dirname, "deployment.json");
const ARTIFACTS_DIR = path.resolve(__dirname, "../contracts/artifacts/contracts");

function loadAbi(contractFile, contractName) {
  const p = path.join(ARTIFACTS_DIR, contractFile, `${contractName}.json`);
  return JSON.parse(fs.readFileSync(p, "utf8")).abi;
}

async function getContext() {
  const dep = JSON.parse(fs.readFileSync(DEPLOY_PATH, "utf8"));
  const provider = new ethers.JsonRpcProvider(dep.rpcUrl);
  const signers = {};
  for (const [key, info] of Object.entries(dep.accounts)) {
    signers[key] = await provider.getSigner(info.index);
  }
  const token = new ethers.Contract(dep.contracts.ShardToken, loadAbi("ShardToken.sol", "ShardToken"), provider);
  const registry = new ethers.Contract(
    dep.contracts.ModelRegistry,
    loadAbi("ModelRegistry.sol", "ModelRegistry"),
    provider
  );
  const court = new ethers.Contract(
    dep.contracts.StakingCourt,
    loadAbi("StakingCourt.sol", "StakingCourt"),
    provider
  );
  const broker = new ethers.Contract(
    dep.contracts.TicketBroker,
    loadAbi("TicketBroker.sol", "TicketBroker"),
    provider
  );
  return { dep, provider, signers, token, registry, court, broker };
}

async function cmdState() {
  const { dep, token, registry, court, broker } = await getContext();
  const model = await registry.getModel(dep.modelId);
  const vault = await broker.vaults(dep.accounts.user.address);

  const workers = {};
  for (const key of ["worker0", "worker1", "worker2", "cheater1"]) {
    const addr = dep.accounts[key].address;
    const wInfo = await court.workers(addr);
    const bal = await token.balanceOf(addr);
    workers[key] = {
      address: addr,
      nodeId: dep.accounts[key].nodeId,
      stage: dep.accounts[key].stage,
      stakeShard: ethers.formatEther(wInfo.stake),
      active: wInfo.active,
      balanceShard: ethers.formatEther(bal),
    };
  }

  const out = {
    model: {
      modelId: dep.modelId,
      modelName: model.modelName,
      licenseId: model.licenseId,
      edgeCid: model.edgeCid,
      stageCids: Array.from(model.stageCids),
      tauCosBps: Number(model.tauCosBps),
      tauRelBps: Number(model.tauRelBps),
      active: model.active,
    },
    contracts: dep.contracts,
    totalSupplyShard: ethers.formatEther(await token.totalSupply()),
    user: {
      address: dep.accounts.user.address,
      walletBalanceShard: ethers.formatEther(await token.balanceOf(dep.accounts.user.address)),
      escrowDepositShard: ethers.formatEther(vault.deposit),
    },
    verifier: {
      address: dep.accounts.verifier.address,
      stakeShard: ethers.formatEther(await court.verifierStake(dep.accounts.verifier.address)),
      balanceShard: ethers.formatEther(await token.balanceOf(dep.accounts.verifier.address)),
    },
    workers,
  };
  console.log(JSON.stringify(out));
}

async function cmdPay(workerKey, faceValueShard, nonceStr) {
  const { dep, signers, broker } = await getContext();
  const userSigner = signers.user;
  const workerSigner = signers[workerKey];
  if (!workerSigner) throw new Error(`Unknown workerKey: ${workerKey}`);

  const faceValue = ethers.parseEther(faceValueShard);
  const maxU256 = (1n << 256n) - 1n;
  const winProb = maxU256 / 2n; // 50% lottery for live demo visibility
  const nonce = BigInt(nonceStr);

  // Find a winning recipientRand for this demo ticket
  let ticket, rand, sig;
  for (let r = 1n; r < 200n; r++) {
    const randHash = ethers.solidityPackedKeccak256(["uint256"], [r]);
    const candidate = {
      recipient: dep.accounts[workerKey].address,
      sender: dep.accounts.user.address,
      faceValue,
      winProb,
      senderNonce: nonce,
      recipientRandHash: randHash,
    };
    const ticketHash = await broker.getTicketHash(candidate);
    const roll = BigInt(ethers.solidityPackedKeccak256(["bytes32", "uint256"], [ticketHash, r]));
    if (roll < winProb) {
      ticket = candidate;
      rand = r;
      sig = await userSigner.signMessage(ethers.getBytes(ticketHash));
      break;
    }
  }

  const tx = await broker.connect(workerSigner).redeemWinningTicket(ticket, sig, rand);
  const receipt = await tx.wait();
  console.log(
    JSON.stringify({
      ok: true,
      workerKey,
      recipient: dep.accounts[workerKey].address,
      faceValueShard,
      txHash: receipt.hash,
      blockNumber: receipt.blockNumber,
    })
  );
}

async function cmdSlash(workerKey) {
  const { dep, signers, court } = await getContext();
  const workerAddr = dep.accounts[workerKey].address;
  const verifierAddr = dep.accounts.verifier.address;
  const wInfo = await court.workers(workerAddr);
  if (!wInfo.active || wInfo.stake === 0n) {
    console.log(JSON.stringify({ ok: false, alreadySlashed: true, workerKey, workerAddr }));
    return;
  }
  const tx = await court.connect(signers.dao).slashWorker(workerAddr, verifierAddr);
  const receipt = await tx.wait();
  console.log(
    JSON.stringify({
      ok: true,
      alreadySlashed: false,
      workerKey,
      workerAddr,
      whistleblower: verifierAddr,
      txHash: receipt.hash,
      blockNumber: receipt.blockNumber,
    })
  );
}

async function main() {
  const [cmd, ...args] = process.argv.slice(2);
  if (cmd === "state") return cmdState();
  if (cmd === "pay") return cmdPay(args[0], args[1], args[2]);
  if (cmd === "slash") return cmdSlash(args[0]);
  throw new Error(`Unknown command: ${cmd}`);
}

main().catch((err) => {
  console.error(JSON.stringify({ error: err.message }));
  process.exit(1);
});
