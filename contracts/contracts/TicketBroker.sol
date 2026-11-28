// SPDX-License-Identifier: CC-BY-4.0
pragma solidity ^0.8.24;

import "./ShardToken.sol";

/**
 * @title TicketBroker
 * @notice Single-Escrow Probabilistic Micropayments (Whitepaper v0.2, Sec. 5.1;
 *         inspired by Pass & shelat CCS 2015 and Livepeer Streamflow).
 *
 *         Users deposit once into a single escrow vault (with a 24-hour withdrawal
 *         thaw delay). During dynamic multi-hop inference, clients sign off-chain
 *         lottery tickets with (faceValue, winProb). Only winning tickets
 *         (keccak256(ticketHash, recipientRand) < winProb) hit L2 on-chain!
 */
contract TicketBroker {
    ShardToken public immutable token;
    uint64 public constant WITHDRAW_THAW_SECONDS = 24 hours;

    struct SenderVault {
        uint256 deposit;
        uint64 withdrawUnlockTime;
    }

    struct Ticket {
        address recipient;
        address sender;
        uint256 faceValue;
        uint256 winProb;            // Out of type(uint256).max
        uint256 senderNonce;
        bytes32 recipientRandHash;  // keccak256(abi.encodePacked(recipientRand))
    }

    mapping(address => SenderVault) public vaults;
    mapping(bytes32 => bool) public usedTickets;

    event Deposited(address indexed sender, uint256 amount);
    event UnlockRequested(address indexed sender, uint64 unlockTime);
    event Withdrawn(address indexed sender, uint256 amount);
    event WinningTicketRedeemed(
        bytes32 indexed ticketHash,
        address indexed sender,
        address indexed recipient,
        uint256 faceValue
    );

    constructor(address tokenAddress) {
        token = ShardToken(tokenAddress);
    }

    function deposit(uint256 amount) external {
        require(amount > 0, "TicketBroker: zero deposit");
        require(token.transferFrom(msg.sender, address(this), amount), "TicketBroker: transfer failed");
        vaults[msg.sender].deposit += amount;
        vaults[msg.sender].withdrawUnlockTime = 0; // Cancel pending unlock on top-up
        emit Deposited(msg.sender, amount);
    }

    function requestUnlock() external {
        require(vaults[msg.sender].deposit > 0, "TicketBroker: empty vault");
        uint64 unlockAt = uint64(block.timestamp + WITHDRAW_THAW_SECONDS);
        vaults[msg.sender].withdrawUnlockTime = unlockAt;
        emit UnlockRequested(msg.sender, unlockAt);
    }

    function withdraw() external {
        SenderVault storage v = vaults[msg.sender];
        require(v.withdrawUnlockTime != 0 && block.timestamp >= v.withdrawUnlockTime, "TicketBroker: thaw period active");
        uint256 amount = v.deposit;
        require(amount > 0, "TicketBroker: nothing to withdraw");
        v.deposit = 0;
        v.withdrawUnlockTime = 0;
        require(token.transfer(msg.sender, amount), "TicketBroker: withdraw failed");
        emit Withdrawn(msg.sender, amount);
    }

    function getTicketHash(Ticket calldata ticket) public view returns (bytes32) {
        return keccak256(
            abi.encode(
                block.chainid,
                address(this),
                ticket.recipient,
                ticket.sender,
                ticket.faceValue,
                ticket.winProb,
                ticket.senderNonce,
                ticket.recipientRandHash
            )
        );
    }

    function redeemWinningTicket(
        Ticket calldata ticket,
        bytes calldata senderSig,
        uint256 recipientRand
    ) external {
        require(msg.sender == ticket.recipient, "TicketBroker: only recipient");
        require(keccak256(abi.encodePacked(recipientRand)) == ticket.recipientRandHash, "TicketBroker: bad rand preimage");

        bytes32 ticketHash = getTicketHash(ticket);
        require(!usedTickets[ticketHash], "TicketBroker: ticket already redeemed");

        // Verify sender's EIP-191 personal_sign signature over ticketHash
        bytes32 ethSigned = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", ticketHash));
        address recovered = _recoverSigner(ethSigned, senderSig);
        require(recovered == ticket.sender, "TicketBroker: invalid sender signature");

        // Verify probabilistic lottery win condition
        uint256 roll = uint256(keccak256(abi.encodePacked(ticketHash, recipientRand)));
        require(roll < ticket.winProb, "TicketBroker: ticket did not win");

        SenderVault storage v = vaults[ticket.sender];
        require(v.deposit >= ticket.faceValue, "TicketBroker: insufficient sender escrow");

        usedTickets[ticketHash] = true;
        unchecked {
            v.deposit -= ticket.faceValue;
        }
        require(token.transfer(ticket.recipient, ticket.faceValue), "TicketBroker: payout failed");

        emit WinningTicketRedeemed(ticketHash, ticket.sender, ticket.recipient, ticket.faceValue);
    }

    function _recoverSigner(bytes32 digest, bytes memory sig) internal pure returns (address) {
        require(sig.length == 65, "TicketBroker: invalid sig length");
        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := mload(add(sig, 32))
            s := mload(add(sig, 64))
            v := byte(0, mload(add(sig, 96)))
        }
        if (v < 27) v += 27;
        require(v == 27 || v == 28, "TicketBroker: invalid sig v");
        return ecrecover(digest, v, r, s);
    }
}
