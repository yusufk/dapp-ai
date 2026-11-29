"""
Pretrained Qwen2.5-0.5B-Instruct Sharder.

Downloads `Qwen/Qwen2.5-0.5B-Instruct` (`model.safetensors`, `config.json`,
`tokenizer.json`) from HuggingFace Hub, splits its 24 Transformer layers into
K contiguous `.safetensors` shards (stored in FP32/BF16-safe float32 or bfloat16),
hashes every shard into a canonical IPFS CIDv1, and emits `manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from ipfs_utils import compute_cid
from qwen_model import Qwen2Config

REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def shard_pretrained_qwen(output_dir: Path, num_stages: int = 3) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading/loading {REPO_ID} (config, tokenizer, model.safetensors)...")
    cfg_path = hf_hub_download(repo_id=REPO_ID, filename="config.json")
    tok_path = hf_hub_download(repo_id=REPO_ID, filename="tokenizer.json")
    weights_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors")

    shutil.copy2(tok_path, output_dir / "tokenizer.json")
    raw_cfg = json.loads(Path(cfg_path).read_text())
    qcfg = Qwen2Config.from_dict(raw_cfg)
    assert qcfg.num_hidden_layers % num_stages == 0

    raw_sd = load_file(weights_path)

    # Convert weights to float32 for universal Intel x86 CPU compatibility
    def to_cpu_f32(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.float32).contiguous()

    embed_w = to_cpu_f32(raw_sd["model.embed_tokens.weight"])
    lm_head_w = (
        to_cpu_f32(raw_sd["lm_head.weight"])
        if "lm_head.weight" in raw_sd
        else embed_w.clone().contiguous()
    )
    edge_sd = {
        "embed_tokens.weight": embed_w,
        "norm.weight": to_cpu_f32(raw_sd["model.norm.weight"]),
        "lm_head.weight": lm_head_w,
    }
    edge_path = output_dir / "edge.safetensors"
    save_file(edge_sd, str(edge_path))
    edge_cid = compute_cid(edge_path)

    layers_per_stage = qcfg.num_hidden_layers // num_stages
    stages: List[Dict[str, object]] = []

    for stage_idx in range(num_stages):
        start_layer = stage_idx * layers_per_stage
        end_layer = start_layer + layers_per_stage
        stage_sd: Dict[str, torch.Tensor] = {}

        for local_idx, global_idx in enumerate(range(start_layer, end_layer)):
            prefix_in = f"model.layers.{global_idx}."
            prefix_out = f"layers.{local_idx}."
            for k, v in raw_sd.items():
                if k.startswith(prefix_in):
                    suffix = k[len(prefix_in) :]
                    stage_sd[f"{prefix_out}{suffix}"] = to_cpu_f32(v)

        shard_file = output_dir / f"stage_{stage_idx}.safetensors"
        save_file(stage_sd, str(shard_file))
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
        "model_id": REPO_ID,
        "arch": "qwen2",
        "license_id": "Apache-2.0",
        "eos_token_ids": [151645, 151643],
        "config": qcfg.to_dict(),
        "edge": {
            "file": edge_path.name,
            "size_bytes": edge_path.stat().st_size,
            "ipfs_cid": edge_cid,
        },
        "stages": stages,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Shard pretrained Qwen2.5-0.5B-Instruct into IPFS-hashed stages")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "shards_qwen")
    parser.add_argument("--stages", type=int, default=3)
    args = parser.parse_args()

    manifest = shard_pretrained_qwen(args.out, num_stages=args.stages)
    print(f"Sharded {manifest['model_id']} into {args.out}:")
    print(f"  Edge  : {manifest['edge']['ipfs_cid']} ({manifest['edge']['size_bytes']/1e6:.1f} MB)")
    for s in manifest["stages"]:
        print(
            f"  Stage {s['stage_id']} [L{s['start_layer']}-L{s['end_layer']-1}]: "
            f"{s['ipfs_cid']} ({s['size_bytes']/1e6:.1f} MB)"
        )


if __name__ == "__main__":
    main()
