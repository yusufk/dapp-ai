const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("dapp-ai Phase 2 Ethereum L2 Smart Contracts", function () {
  let token, registry, court, broker;
  let dao, user, worker, verifier, lazyVerifier;

  beforeEach(async function () {
    [dao, user, worker, verifier, lazyVerifier] = await ethers.getSigners();

    const ShardToken = await ethers.getContractFactory("ShardToken");
    token = await ShardToken.deploy(ethers.parseEther("1000000"));

    const ModelRegistry = await ethers.getContractFactory("ModelRegistry");
    registry = await ModelRegistry.deploy();

    const StakingCourt = await ethers.getContractFactory("StakingCourt");
    court = await StakingCourt.deploy(await token.getAddress());

    const TicketBroker = await ethers.getContractFactory("TicketBroker");
    broker = await TicketBroker.deploy(await token.getAddress());

    // Distribute SHARD tokens to participants
    await token.transfer(user.address, ethers.parseEther("500"));
    await token.transfer(worker.address, ethers.parseEther("500"));
    await token.transfer(verifier.address, ethers.parseEther("500"));
    await token.transfer(lazyVerifier.address, ethers.parseEther("500"));
  });

  it("ModelRegistry: anchors canonical IPFS CIDs and PoI tolerances on-chain", async function () {
    const stageCids = [
      "bafybeiceb2t7jev5ujzf7xckdctstage0",
      "bafybeiddulvkel4f6fmzqmf4xdwstage1",
      "bafybeiguw2bwgziqcnqz76ms2j7stage2",
    ];
    const tx = await registry.registerModel(
      "openai-community/gpt2",
      "MIT",
      "bafybeiedgecid000000000000000",
      stageCids,
      150, // tau_cos = 0.015
      800  // tau_rel = 0.08
    );
    await tx.wait();

    expect(await registry.modelCount()).to.equal(1);
    const modelId = await registry.modelIds(0);
    const m = await registry.getModel(modelId);
    expect(m.modelName).to.equal("openai-community/gpt2");
    expect(m.stageCids.length).to.equal(3);
    expect(m.tauCosBps).to.equal(150);
    expect(m.tauRelBps).to.equal(800);
    expect(m.active).to.equal(true);
  });

  it("StakingCourt: slashes cheating worker, pays 50% whistleblower bounty, burns 50%", async function () {
    const modelId = ethers.keccak256(ethers.toUtf8Bytes("gpt2-v1"));
    const stakeAmt = ethers.parseEther("200");

    await token.connect(worker).approve(await court.getAddress(), stakeAmt);
    await court.connect(worker).stakeAsWorker(modelId, 1, stakeAmt);

    await token.connect(verifier).approve(await court.getAddress(), stakeAmt);
    await court.connect(verifier).stakeAsVerifier(stakeAmt);

    const supplyBefore = await token.totalSupply();
    const verifierBalBefore = await token.balanceOf(verifier.address);

    // Proof-of-Inference audit catches cheating worker -> slash!
    await court.slashWorker(worker.address, verifier.address);

    const wInfo = await court.workers(worker.address);
    expect(wInfo.stake).to.equal(0);
    expect(wInfo.active).to.equal(false);

    // 50% bounty (100 SHARD) paid to whistleblower, 50% (100 SHARD) burned
    expect(await token.balanceOf(verifier.address)).to.equal(
      verifierBalBefore + ethers.parseEther("100")
    );
    expect(await token.totalSupply()).to.equal(supplyBefore - ethers.parseEther("100"));
  });

  it("StakingCourt: slashes lazy verifier who rubber-stamps a Seeded Forced-Error Trap", async function () {
    const stakeAmt = ethers.parseEther("150");
    await token.connect(lazyVerifier).approve(await court.getAddress(), stakeAmt);
    await court.connect(lazyVerifier).stakeAsVerifier(stakeAmt);

    const trapId = ethers.keccak256(ethers.toUtf8Bytes("trap-epoch-42-hop-7"));
    await court.registerSeededTrap(trapId, lazyVerifier.address);

    const supplyBefore = await token.totalSupply();
    // Lazy verifier rubber-stamped "Valid" (reportedFraud = false) on a seeded trap!
    await court.resolveSeededTrap(trapId, false);

    expect(await court.verifierStake(lazyVerifier.address)).to.equal(0);
    expect(await token.totalSupply()).to.equal(supplyBefore - stakeAmt);
  });

  it("TicketBroker: settles winning probabilistic lottery ticket and enforces 24h withdraw thaw", async function () {
    const depositAmt = ethers.parseEther("50");
    await token.connect(user).approve(await broker.getAddress(), depositAmt);
    await broker.connect(user).deposit(depositAmt);

    // Prepare a probabilistic ticket with 50% win probability for deterministic search in test
    const maxU256 = (1n << 256n) - 1n;
    const winProb = maxU256 / 2n;
    const faceValue = ethers.parseEther("10");

    // Find a recipientRand that wins the lottery roll
    let winningTicket, winningRand, winningSig;
    for (let rand = 1n; rand < 100n; rand++) {
      const randHash = ethers.solidityPackedKeccak256(["uint256"], [rand]);
      const ticket = {
        recipient: worker.address,
        sender: user.address,
        faceValue,
        winProb,
        senderNonce: 1n,
        recipientRandHash: randHash,
      };
      const ticketHash = await broker.getTicketHash(ticket);
      const roll = BigInt(ethers.solidityPackedKeccak256(["bytes32", "uint256"], [ticketHash, rand]));
      if (roll < winProb) {
        winningTicket = ticket;
        winningRand = rand;
        winningSig = await user.signMessage(ethers.getBytes(ticketHash));
        break;
      }
    }

    const workerBalBefore = await token.balanceOf(worker.address);
    await broker.connect(worker).redeemWinningTicket(winningTicket, winningSig, winningRand);
    expect(await token.balanceOf(worker.address)).to.equal(workerBalBefore + faceValue);

    // Replay attack must revert
    await expect(
      broker.connect(worker).redeemWinningTicket(winningTicket, winningSig, winningRand)
    ).to.be.revertedWith("TicketBroker: ticket already redeemed");

    // Withdrawal thaw delay prevents instant rug-pull
    await broker.connect(user).requestUnlock();
    await expect(broker.connect(user).withdraw()).to.be.revertedWith("TicketBroker: thaw period active");

    // Advance EVM time by 24 hours -> user withdraws remaining 40 SHARD
    await ethers.provider.send("evm_increaseTime", [24 * 3600 + 1]);
    await ethers.provider.send("evm_mine");
    await broker.connect(user).withdraw();
    expect((await broker.vaults(user.address)).deposit).to.equal(0);
  });
});
