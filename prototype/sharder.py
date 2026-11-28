"""
Model Sharder: partitions a Transformer into an edge module + K contiguous
pipeline stages saved as immutable `.safetensors` files, hashes each shard
into an IPFS CID, and emits `manifest.json` (the on-chain ModelRegistry schema).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import save_file

from ipfs_utils import compute_cid
from model import FullTransformer, ModelConfig


def shard_model(
    output_dir: Path,
    num_stages: int = 3,
    seed: int = 42,
    config: ModelConfig | None = None,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = config or ModelConfig()
    assert config.n_layer % num_stages == 0, "n_layer must be divisible by num_stages"

    torch.manual_seed(seed)
    model = FullTransformer(config)
    model.eval()

    # Save monolithic reference weights for equivalence testing
    ref_path = output_dir / "reference_full.safetensors"
    save_file(model.state_dict(), str(ref_path))

    # Save edge module (wte, wpe, ln_f, lm_head)
    edge_path = output_dir / "edge.safetensors"
    save_file(model.edge.state_dict(), str(edge_path))
    edge_cid = compute_cid(edge_path)

    layers_per_stage = config.n_layer // num_stages
    stages: List[Dict[str, object]] = []

    for stage_idx in range(num_stages):
        start_layer = stage_idx * layers_per_stage
        end_layer = start_layer + layers_per_stage

        stage_state: Dict[str, torch.Tensor] = {}
        for local_idx, global_idx in enumerate(range(start_layer, end_layer)):
            block_sd = model.blocks[global_idx].state_dict()
            for k, v in block_sd.items():
                stage_state[f"blocks.{local_idx}.{k}"] = v.contiguous()

        shard_file = output_dir / f"stage_{stage_idx}.safetensors"
        save_file(stage_state, str(shard_file))
        cid = compute_cid(shard_file)

        stages.append(
            {
                "stage_id": stage_idx,
                "start_layer": start_layer,
                "end_layer": end_layer,
                "file": shard_file.name,
                "size_bytes": shard_file.stat().st_size,
                "ipfs_cid": cid,
            }
        )

    manifest = {
        "model_id": "dapp-ai-gpt-proto-12L",
        "config": config.to_dict(),
        "edge": {
            "file": edge_path.name,
            "size_bytes": edge_path.stat().st_size,
            "ipfs_cid": edge_cid,
        },
        "stages": stages,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard a Transformer and compute IPFS CIDs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "shards")
    parser.add_argument("--stages", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = shard_model(args.out, num_stages=args.stages, seed=args.seed)
    print(f"Wrote manifest to {args.out / 'manifest.json'}")
    print(f"  Edge CID: {manifest['edge']['ipfs_cid']} ({manifest['edge']['size_bytes']:,} bytes)")
    for s in manifest["stages"]:
        print(
            f"  Stage {s['stage_id']} [L{s['start_layer']}-L{s['end_layer']-1}]: "
            f"{s['ipfs_cid']} ({s['size_bytes']:,} bytes)"
        )


if __name__ == "__main__":
    main()
