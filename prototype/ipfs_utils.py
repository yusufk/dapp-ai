"""
IPFS Content Identifier (CID) utilities.

Uses the local `ipfs add --only-hash -Q` binary when available to produce
canonical IPFS CIDv0/CIDv1 hashes without requiring an online daemon, with a
deterministic SHA-256 fallback if `ipfs` is unavailable.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path


def compute_cid(file_path: Path) -> str:
    """Compute the IPFS CID for a shard file."""
    ipfs_bin = shutil.which("ipfs")
    if ipfs_bin:
        try:
            proc = subprocess.run(
                [ipfs_bin, "add", "--only-hash", "-Q", "--cid-version=1", str(file_path)],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            cid = proc.stdout.strip()
            if cid:
                return cid
        except Exception:
            pass

    # Deterministic SHA-256 multihash fallback
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"
