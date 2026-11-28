// SPDX-License-Identifier: CC-BY-4.0
pragma solidity ^0.8.24;

/**
 * @title ModelRegistry
 * @notice On-chain registry anchoring immutable IPFS CIDs for sharded open-weights
 *         LLMs and their calibrated Proof-of-Inference tolerance bounds (Whitepaper v0.2, Sec. 2.3 & 6.3).
 */
contract ModelRegistry {
    struct ModelManifest {
        string modelName;
        string licenseId;       // e.g. "Apache-2.0", "MIT"
        string edgeCid;         // IPFS CIDv1 for embeddings + LM head
        string[] stageCids;     // Ordered IPFS CIDv1s for pipeline stages 0..K-1
        uint16 tauCosBps;       // Max cosine drift in basis points (e.g. 150 = 0.015)
        uint16 tauRelBps;       // Max relative L2 drift in basis points (e.g. 800 = 0.08)
        bool active;
        uint64 registeredAt;
    }

    address public dao;
    mapping(bytes32 => ModelManifest) private _models;
    bytes32[] public modelIds;

    event ModelRegistered(
        bytes32 indexed modelId,
        string modelName,
        uint256 numStages,
        uint16 tauCosBps,
        uint16 tauRelBps
    );
    event ModelStatusChanged(bytes32 indexed modelId, bool active);

    modifier onlyDao() {
        require(msg.sender == dao, "ModelRegistry: only DAO");
        _;
    }

    constructor() {
        dao = msg.sender;
    }

    function registerModel(
        string calldata modelName,
        string calldata licenseId,
        string calldata edgeCid,
        string[] calldata stageCids,
        uint16 tauCosBps,
        uint16 tauRelBps
    ) external onlyDao returns (bytes32 modelId) {
        require(stageCids.length > 0, "ModelRegistry: empty stages");
        modelId = keccak256(abi.encodePacked(modelName, edgeCid, block.timestamp));
        require(_models[modelId].registeredAt == 0, "ModelRegistry: already exists");

        ModelManifest storage m = _models[modelId];
        m.modelName = modelName;
        m.licenseId = licenseId;
        m.edgeCid = edgeCid;
        for (uint256 i = 0; i < stageCids.length; i++) {
            m.stageCids.push(stageCids[i]);
        }
        m.tauCosBps = tauCosBps;
        m.tauRelBps = tauRelBps;
        m.active = true;
        m.registeredAt = uint64(block.timestamp);

        modelIds.push(modelId);
        emit ModelRegistered(modelId, modelName, stageCids.length, tauCosBps, tauRelBps);
    }

    function setModelActive(bytes32 modelId, bool active) external onlyDao {
        require(_models[modelId].registeredAt != 0, "ModelRegistry: unknown model");
        _models[modelId].active = active;
        emit ModelStatusChanged(modelId, active);
    }

    function getModel(bytes32 modelId)
        external
        view
        returns (
            string memory modelName,
            string memory licenseId,
            string memory edgeCid,
            string[] memory stageCids,
            uint16 tauCosBps,
            uint16 tauRelBps,
            bool active
        )
    {
        ModelManifest storage m = _models[modelId];
        require(m.registeredAt != 0, "ModelRegistry: unknown model");
        return (m.modelName, m.licenseId, m.edgeCid, m.stageCids, m.tauCosBps, m.tauRelBps, m.active);
    }

    function modelCount() external view returns (uint256) {
        return modelIds.length;
    }
}
