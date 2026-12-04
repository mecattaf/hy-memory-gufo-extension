"""Capture the released HYV3 CPU RoPE profile without importing the extension."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch


PINNED_TORCH_GIT = "a8ec1f47c5b233927bf23f5cd8f68db3475af226"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if torch.version.git_version != PINNED_TORCH_GIT:
        raise RuntimeError("This fixture requires the pinned reference Torch source")
    theta, dimension = 11158840.0, 128
    frequencies = 1.0 / (
        theta ** (torch.arange(0, dimension, 2, dtype=torch.float32, device="cpu") / dimension)
    )
    bits = frequencies.view(torch.int32).tolist()
    raw = struct.pack("<64I", *bits)
    report = {
        "schema": "hymemory.released-rope-profile.v1",
        "model": "tencent/Hy-Memory-30B-A3B",
        "model_revision": "64a460a94d5498b7316fb02395c72d01c47a7347",
        "head_dim": dimension,
        "rope_theta": theta,
        "expression": "1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))",
        "model_source": "https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/hy_v3/modeling_hy_v3.py",
        "model_source_sha256": "acd5e211021531ffa5d58aa51810b417e9ee841023ddee18d3163bd04b14df41",
        "torch_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "little_endian_f32_sha256": hashlib.sha256(raw).hexdigest(),
        "f32_bits_hex": [f"{word:08x}" for word in bits],
        "scope": "Derived nonpersistent F32 model constants before device transfer; independently matched against the actual unchanged teacher model buffer",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["little_endian_f32_sha256"])


if __name__ == "__main__":
    main()
