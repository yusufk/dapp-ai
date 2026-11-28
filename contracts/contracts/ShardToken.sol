// SPDX-License-Identifier: CC-BY-4.0
pragma solidity ^0.8.24;

/**
 * @title ShardToken (SHARD)
 * @notice Minimal ERC-20 token supporting Burn-and-Mint Equilibrium (BME) for
 *         the dapp-ai decentralized LLM inference protocol (Whitepaper v0.2, Sec. 7.2).
 */
contract ShardToken {
    string public constant name = "Shard AI Token";
    string public constant symbol = "SHARD";
    uint8 public constant decimals = 18;

    uint256 public totalSupply;
    address public dao;

    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    event Transfer(address indexed from, address indexed to, uint256 value);
    event Approval(address indexed owner, address indexed spender, uint256 value);
    event Burned(address indexed from, uint256 amount);

    modifier onlyDao() {
        require(msg.sender == dao, "ShardToken: only DAO");
        _;
    }

    constructor(uint256 initialSupply) {
        dao = msg.sender;
        _mint(msg.sender, initialSupply);
    }

    function mint(address to, uint256 amount) external onlyDao {
        _mint(to, amount);
    }

    function burn(uint256 amount) external {
        require(balanceOf[msg.sender] >= amount, "ShardToken: insufficient balance");
        unchecked {
            balanceOf[msg.sender] -= amount;
            totalSupply -= amount;
        }
        emit Transfer(msg.sender, address(0), amount);
        emit Burned(msg.sender, amount);
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        emit Approval(msg.sender, spender, amount);
        return true;
    }

    function transfer(address to, uint256 amount) external returns (bool) {
        _transfer(msg.sender, to, amount);
        return true;
    }

    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        uint256 allowed = allowance[from][msg.sender];
        require(allowed >= amount, "ShardToken: insufficient allowance");
        if (allowed != type(uint256).max) {
            unchecked {
                allowance[from][msg.sender] = allowed - amount;
            }
        }
        _transfer(from, to, amount);
        return true;
    }

    function _mint(address to, uint256 amount) internal {
        require(to != address(0), "ShardToken: mint to zero");
        totalSupply += amount;
        unchecked {
            balanceOf[to] += amount;
        }
        emit Transfer(address(0), to, amount);
    }

    function _transfer(address from, address to, uint256 amount) internal {
        require(to != address(0), "ShardToken: transfer to zero");
        require(balanceOf[from] >= amount, "ShardToken: insufficient balance");
        unchecked {
            balanceOf[from] -= amount;
            balanceOf[to] += amount;
        }
        emit Transfer(from, to, amount);
    }
}
