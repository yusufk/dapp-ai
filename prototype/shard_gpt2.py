"""
Real Pretrained GPT-2 Sharder.

Downloads OpenAI's pretrained `gpt2` (`model.safetensors`, 124M parameters)
from HuggingFace Hub, converts its Conv1D weights into standard PyTorch Linear
weights compatible with `model.py`, splits the 12 Transformer layers into
K contiguous `.safetensors` shards, computes canonical IPFS CIDv1s, and writes
`manifest.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from ipfs_utils import compute_cid
from model import ModelConfig

GPT2_CONFIG = ModelConfig(
    vocab_size=50257,
    n_layer=12,
    n_head=12,
    n_embd=768,
    block_size=1024,
)

# GPT-2 stores Conv1D weights as [in_features, out_features]; PyTorch nn.Linear uses [out, in].
TRANSPOSE_SUFFIXES = (
    "attn.c_attn.weight",
    "attn.c_proj.weight",
    "mlp.c_fc.weight",
    "mlp.c_proj.weight",
)


def _strip_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Handle both `h.0...` and `transformer.h.0...` key conventions."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k[len("transformer.") :] if k.startswith("transformer.") else k
        out[nk] = v
    return out


def shard_pretrained_gpt2(output_dir: Path, num_stages: int = 3) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    assert GPT2_CONFIG.n_layer % num_stages == 0

    print("Downloading/loading pretrained openai-community/gpt2 (model.safetensors)...")
    weights_path = hf_hub_download(repo_id="openai-community/gpt2", filename="model.safetensors")
    raw_sd = _strip_prefix(load_file(weights_path))

    # Build EdgeModule state dict
    edge_sd = {
        "wte.weight": raw_sd["wte.weight"].contiguous(),
        "wpe.weight": raw_sd["wpe.weight"].contiguous(),
        "ln_f.weight": raw_sd["ln_f.weight"].contiguous(),
        "ln_f.bias": raw_sd["ln_f.bias"].contiguous(),
        # GPT-2 ties lm_head to wte
        "lm_head.weight": raw_sd["wte.weight"].clone().contiguous(),
    }
    edge_path = output_dir / "edge.safetensors"
    save_file(edge_sd, str(edge_path))
    edge_cid = compute_cid(edge_path)

    layers_per_stage = GPT2_CONFIG.n_layer // num_stages
    stages: List[Dict[str, object]] = []

    for stage_idx in range(num_stages):
        start_layer = stage_idx * layers_per_stage
        end_layer = start_layer + layers_per_stage
        stage_sd: Dict[str, torch.Tensor] = {}

        for local_idx, global_idx in enumerate(range(start_layer, end_layer)):
            prefix_in = f"h.{global_idx}."
            prefix_out = f"blocks.{local_idx}."
            for k, v in raw_sd.items():
                if not k.startswith(prefix_in):
                    continue
                suffix = k[len(prefix_in) :]
                if suffix == "attn.bias":
                    # Precomputed causal mask buffer in HF GPT-2; our CausalSelfAttention computes dynamically
                    continue
                tensor = v.t().contiguous() if suffix.endswith(TRANSPOSE_SUFFIXES) else v.contiguous()
                stage_sd[f"{prefix_out}{suffix}"] = tensor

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
        "model_id": "openai-community/gpt2",
        "config": GPT2_CONFIG.to_dict(),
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
    parser = argparse.ArgumentParser(description="Shard pretrained GPT-2 into IPFS-hashed stages")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "shards_gpt2")
    parser.add_argument("--stages", type=int, default=3)
    args = parser.parse_args()

    manifest = shard_pretrained_gpt2(args.out, num_stages=args.stages)
    print(f"Sharded {manifest['model_id']} into {args.out}:")
    print(f"  Edge  : {manifest['edge']['ipfs_cid']} ({manifest['edge']['size_bytes']/1e6:.1f} MB)")
    for s in manifest["stages"]:
        print(
            f"  Stage {s['stage_id']} [L{s['start_layer']}-L{s['end_layer']-1}]: "
            f"{s['ipfs_cid']} ({s['size_bytes']/1e6:.1f} MB)"
        )


if __name__ == "__main__":
    main()
