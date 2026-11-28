// SPDX-License-Identifier: CC-BY-4.0
pragma solidity ^0.8.24;

import "./ShardToken.sol";

/**
 * @title StakingCourt
 * @notice Manages worker & verifier collateral, Proof-of-Inference fraud slashing
 *         with whistleblower bounties, and Seeded Forced-Error Traps that slash
 *         lazy verifiers (Whitepaper v0.2, Sections 6.4 & 6.5).
 */
contract StakingCourt {
    ShardToken public immutable token;
    address public immutable courtArbiter; // Protocol audit dispatcher / DAO multisig

    uint256 public constant MIN_WORKER_STAKE = 100 ether;
    uint256 public constant MIN_VERIFIER_STAKE = 100 ether;
    uint16 public constant WHISTLEBLOWER_BPS = 5000; // 50% of slashed stake to honest verifier; 50% burned

    struct WorkerInfo {
        uint256 stake;
        bytes32 modelId;
        uint16 stageId;
        bool active;
    }

    struct SeededTrap {
        bytes32 trapId;
        address assignedVerifier;
        bool resolved;
    }

    mapping(address => WorkerInfo) public workers;
    mapping(address => uint256) public verifierStake;
    mapping(bytes32 => SeededTrap) public traps;

    event WorkerStaked(address indexed worker, bytes32 indexed modelId, uint16 stageId, uint256 amount);
    event VerifierStaked(address indexed verifier, uint256 amount);
    event WorkerSlashed(address indexed worker, address indexed whistleblower, uint256 slashedAmount, uint256 bounty);
    event TrapCreated(bytes32 indexed trapId, address indexed verifier);
    event TrapResolved(bytes32 indexed trapId, address indexed verifier, bool caughtTrap, uint256 delta);

    modifier onlyArbiter() {
        require(msg.sender == courtArbiter, "StakingCourt: only arbiter");
        _;
    }

    constructor(address tokenAddress) {
        token = ShardToken(tokenAddress);
        courtArbiter = msg.sender;
    }

    function stakeAsWorker(bytes32 modelId, uint16 stageId, uint256 amount) external {
        require(amount >= MIN_WORKER_STAKE, "StakingCourt: below min worker stake");
        require(token.transferFrom(msg.sender, address(this), amount), "StakingCourt: transfer failed");

        WorkerInfo storage w = workers[msg.sender];
        w.stake += amount;
        w.modelId = modelId;
        w.stageId = stageId;
        w.active = true;

        emit WorkerStaked(msg.sender, modelId, stageId, amount);
    }

    function stakeAsVerifier(uint256 amount) external {
        require(amount >= MIN_VERIFIER_STAKE, "StakingCourt: below min verifier stake");
        require(token.transferFrom(msg.sender, address(this), amount), "StakingCourt: transfer failed");
        verifierStake[msg.sender] += amount;
        emit VerifierStaked(msg.sender, amount);
    }

    /**
     * @notice Slash a cheating worker whose audited activation exceeded calibrated
     *         (tau_cos, tau_rel) bounds. Pays 50% bounty to whistleblower and burns 50%.
     */
    function slashWorker(address worker, address whistleblower) external onlyArbiter {
        WorkerInfo storage w = workers[worker];
        require(w.active && w.stake > 0, "StakingCourt: worker not active");
        require(verifierStake[whistleblower] >= MIN_VERIFIER_STAKE, "StakingCourt: invalid whistleblower");

        uint256 slashed = w.stake;
        w.stake = 0;
        w.active = false;

        uint256 bounty = (slashed * WHISTLEBLOWER_BPS) / 10000;
        uint256 burnAmount = slashed - bounty;

        require(token.transfer(whistleblower, bounty), "StakingCourt: bounty transfer failed");
        token.burn(burnAmount);

        emit WorkerSlashed(worker, whistleblower, slashed, bounty);
    }

    /**
     * @notice Register a protocol-generated Seeded Forced-Error Trap assigned to a verifier
     *         (solves the Verifier's Dilemma — Whitepaper v0.2, Sec. 6.5).
     */
    function registerSeededTrap(bytes32 trapId, address assignedVerifier) external onlyArbiter {
        require(verifierStake[assignedVerifier] >= MIN_VERIFIER_STAKE, "StakingCourt: not staked verifier");
        require(traps[trapId].assignedVerifier == address(0), "StakingCourt: trap exists");
        traps[trapId] = SeededTrap({trapId: trapId, assignedVerifier: assignedVerifier, resolved: false});
        emit TrapCreated(trapId, assignedVerifier);
    }

    /**
     * @notice Resolve a seeded trap.
     *         - If `reportedFraud == true`: verifier actually ran GPU math & caught the trap!
     *         - If `reportedFraud == false`: lazy verifier rubber-stamped "Valid" -> SLASHED!
     */
    function resolveSeededTrap(bytes32 trapId, bool reportedFraud) external onlyArbiter {
        SeededTrap storage t = traps[trapId];
        require(t.assignedVerifier != address(0) && !t.resolved, "StakingCourt: invalid trap");
        t.resolved = true;

        if (!reportedFraud) {
            uint256 slashed = verifierStake[t.assignedVerifier];
            verifierStake[t.assignedVerifier] = 0;
            if (slashed > 0) {
                token.burn(slashed);
            }
            emit TrapResolved(trapId, t.assignedVerifier, false, slashed);
        } else {
            emit TrapResolved(trapId, t.assignedVerifier, true, 0);
        }
    }
}
