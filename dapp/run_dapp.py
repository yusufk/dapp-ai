"""
One-Command Launcher for the Phase 3 Full-Stack Local dApp (`dapp/run_dapp.py`).

Starts:
  1. Local Hardhat Ethereum node on http://127.0.0.1:8545
  2. Deploys ShardToken, ModelRegistry (real GPT-2 IPFS CIDs), StakingCourt, TicketBroker
  3. Starts 4 independent pretrained GPT-2 worker processes (3 honest + 1 cheater)
  4. Starts FastAPI Web Chat dApp server on http://127.0.0.1:8080

Usage:
  python3 dapp/run_dapp.py               # Interactive mode (open http://127.0.0.1:8080)
  python3 dapp/run_dapp.py --smoke-test  # Automated full-stack end-to-end verification
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
CONTRACTS_DIR = ROOT_DIR / "contracts"
PROTO_DIR = ROOT_DIR / "prototype"
DAPP_DIR = Path(__file__).resolve().parent
SHARD_DIR = PROTO_DIR / "shards_gpt2"


def wait_http(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                if resp.status < 500:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {url}")


def wait_rpc(url: str, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    body = json.dumps({"jsonrpc": "2.0", "method": "eth_blockNumber", "params": [], "id": 1}).encode()
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for Hardhat JSON-RPC at {url}")


def post_json(url: str, payload: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the full-stack local dapp-ai stack")
    parser.add_argument("--smoke-test", action="store_true", help="Run automated E2E test and exit")
    parser.add_argument("--model", choices=["qwen", "gpt2"], default="qwen", help="Sharded model to serve (default: qwen)")
    parser.add_argument("--port", type=int, default=None, help="Web server port (default: 8787 interactive, 8788 smoke-test)")
    args = parser.parse_args()
    web_port = args.port or (8788 if args.smoke_test else 8787)
    worker_base_port = 18400 if args.smoke_test else 18300
    base_url = f"http://127.0.0.1:{web_port}"

    shard_dir = PROTO_DIR / ("shards_qwen" if args.model == "qwen" else "shards_gpt2")
    if not (shard_dir / "manifest.json").exists():
        sharder_script = "shard_qwen.py" if args.model == "qwen" else "shard_gpt2.py"
        print(f"[0] Sharding pretrained {args.model}...")
        subprocess.run([sys.executable, str(PROTO_DIR / sharder_script)], check=True)

    run_env = {
        **os.environ,
        "CI": "true",
        "DAPP_SHARD_DIR": str(shard_dir),
        "DAPP_WORKER_BASE_PORT": str(worker_base_port),
    }

    procs: List[subprocess.Popen] = []
    try:
        print("[1/4] Starting local Hardhat Ethereum node on 127.0.0.1:8545...")
        hh_proc = subprocess.Popen(
            ["npx", "hardhat", "node", "--hostname", "127.0.0.1", "--port", "8545"],
            cwd=str(CONTRACTS_DIR),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(hh_proc)
        wait_rpc("http://127.0.0.1:8545")

        print("[2/4] Deploying ShardToken, ModelRegistry, StakingCourt, TicketBroker...")
        subprocess.run(
            ["npx", "hardhat", "run", str(DAPP_DIR / "deploy_local.js"), "--network", "localhost"],
            cwd=str(CONTRACTS_DIR),
            env=run_env,
            check=True,
        )

        print(f"[3/4] Starting 4 pretrained {args.model} shard worker processes...")
        worker_specs = [
            (0, worker_base_port, f"{args.model}-node-0", 0),
            (1, worker_base_port + 1, f"{args.model}-node-1", 0),
            (2, worker_base_port + 2, f"{args.model}-node-2", 0),
            (1, worker_base_port + 3, f"{args.model}-node-1-cheater", 2),
        ]
        for stage, port, node_id, cheat in worker_specs:
            p = subprocess.Popen(
                [
                    sys.executable,
                    str(PROTO_DIR / "worker.py"),
                    "--shards",
                    str(shard_dir),
                    "--stage",
                    str(stage),
                    "--port",
                    str(port),
                    "--node-id",
                    node_id,
                    "--cheat-skip",
                    str(cheat),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            procs.append(p)
        for _, port, _, _ in worker_specs:
            wait_http(f"http://127.0.0.1:{port}/health")

        print(f"[4/4] Starting dApp Web Server on {base_url}...")
        srv = subprocess.Popen(
            [sys.executable, str(DAPP_DIR / "server.py"), "--port", str(web_port)],
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(srv)
        wait_http(f"{base_url}/")

        if args.smoke_test:
            print("\n" + "=" * 72)
            print("RUNNING FULL-STACK END-TO-END SMOKE TEST")
            print("=" * 72)

            # 1. Verify initial on-chain state
            with urllib.request.urlopen(f"{base_url}/api/state") as r:
                init_state = json.loads(r.read().decode("utf-8"))
            print(f"ModelRegistry on-chain: {init_state['model']['modelName']} ({len(init_state['model']['stageCids'])} IPFS stages)")
            print(f"Initial user escrow:    {init_state['user']['escrowDepositShard']} SHARD")
            print(f"Initial cheater stake:  {init_state['workers']['cheater1']['stakeShard']} SHARD")

            # 2. Honest distributed chat -> TicketBroker payouts for all 3 stages
            honest = post_json(
                f"{base_url}/api/chat",
                {
                    "prompt": "Hello, how are you?",
                    "max_tokens": 32,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "repetition_penalty": 1.15,
                    "use_cheater": False,
                },
                timeout=120.0,
            )
            print(f"\n[Honest Chat] {honest['full_text']!r}")
            print(
                f"  Speed: {honest['metrics']['tokens_per_sec']} tok/s | "
                f"INT8 compression: {honest['metrics']['compression_ratio']}x"
            )
            print(
                f"  PoI Audit: cos={honest['audit']['cosine_similarity']}, "
                f"rel_l2={honest['audit']['relative_l2_error']} -> passed={honest['audit']['passed']}"
            )
            print(f"  On-chain TicketBroker payouts: {len(honest['settlement']['payouts'])} txs")
            for p in honest["settlement"]["payouts"]:
                print(f"    -> {p['workerKey']} +{p['faceValueShard']} SHARD (tx={p['txHash'][:18]}...)")
            assert honest["audit"]["passed"] is True
            assert len(honest["settlement"]["payouts"]) == 3
            assert float(honest["chain_state"]["user"]["escrowDepositShard"]) == 197.0

            # 3. Cheating Stage-1 chat -> Residual-Delta PoI catches fraud -> live on-chain slash!
            cheat = post_json(
                f"{base_url}/api/chat",
                {
                    "prompt": "Hello, how are you?",
                    "max_tokens": 8,
                    "use_cheater": True,
                },
                timeout=120.0,
            )
            print(
                f"\n[Cheater Chat] PoI Audit: cos={cheat['audit']['cosine_similarity']}, "
                f"rel_l2={cheat['audit']['relative_l2_error']} -> SLASH={cheat['audit']['slash_recommended']}"
            )
            slash_ev = cheat["settlement"]["slash_event"]
            print(f"  LIVE ON-CHAIN SLASH TX: {slash_ev['txHash']}")
            print(
                f"  Cheater stake after slash: {cheat['chain_state']['workers']['cheater1']['stakeShard']} SHARD | "
                f"Verifier balance: {cheat['chain_state']['verifier']['balanceShard']} SHARD (+100 SHARD bounty!)"
            )
            assert cheat["audit"]["passed"] is False
            assert slash_ev["ok"] is True
            assert float(cheat["chain_state"]["workers"]["cheater1"]["stakeShard"]) == 0.0
            assert float(cheat["chain_state"]["verifier"]["balanceShard"]) == 400.0

            # 4. Drop-in OpenAI-compatible /v1/chat/completions endpoint check
            oai = post_json(
                f"{base_url}/v1/chat/completions",
                {
                    "model": init_state["model"]["modelName"],
                    "messages": [{"role": "user", "content": "What is decentralized AI in one sentence?"}],
                    "max_tokens": 32,
                },
                timeout=120.0,
            )
            print(f"\n[OpenAI /v1/chat/completions] assistant: {oai['choices'][0]['message']['content']!r}")
            print(f"  Settled {len(oai['dapp_ai']['tx_hashes'])} on-chain TicketBroker txs via OpenAI API")
            assert oai["object"] == "chat.completion"
            assert len(oai["dapp_ai"]["tx_hashes"]) == 3

            # 5. Live SSE Token-by-Token Pipeline Stream (/api/chat/stream) check
            stream_req = urllib.request.Request(
                f"{base_url}/api/chat/stream",
                data=json.dumps({"prompt": "Say hi in 5 words.", "max_tokens": 10}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            stream_tokens = 0
            stream_done = False
            with urllib.request.urlopen(stream_req, timeout=120.0) as sr:
                for raw_line in sr:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    ev = json.loads(line[5:].strip())
                    if ev["type"] == "token":
                        assert len(ev["hops"]) == 3
                        stream_tokens += 1
                    elif ev["type"] == "done":
                        assert ev["audit"]["passed"] is True
                        stream_done = True
            print(f"\n[SSE Visualizer /api/chat/stream] streamed {stream_tokens} tokens (3 hops/tok) -> done={stream_done}")
            assert stream_tokens > 0 and stream_done

            # 6. Live Network Explorer telemetry endpoint check
            with urllib.request.urlopen(f"{base_url}/api/network") as r:
                net = json.loads(r.read().decode("utf-8"))
            print(
                f"\n[Network Explorer /api/network] {net['nodesOnline']}/{net['nodesTotal']} nodes online | "
                f"prompts={net['metrics']['total_prompts']} | slashes={net['metrics']['slashes_executed']}"
            )
            assert net["nodesOnline"] == 4
            assert net["metrics"]["total_prompts"] == 4
            assert net["metrics"]["slashes_executed"] == 1

            print("\n" + "=" * 72)
            print("FULL-STACK E2E SMOKE TEST PASSED (GPT-2 + IPFS + HARDHAT EVM + OPENAI API)!")
            print("=" * 72)
        else:
            print(f"\n🚀 dapp-ai is LIVE at {base_url}  (Ctrl+C to stop)")
            signal.pause()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
