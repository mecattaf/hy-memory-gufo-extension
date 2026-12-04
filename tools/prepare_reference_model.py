#!/usr/bin/env python3
"""Prepare metadata for native Transformers loading of unchanged Hy-Memory weights.

This creates an isolated directory; the canonical checkpoint is never edited.
Run with the same pinned Transformers/tokenizer closure as capture_reference.py.
It loads config and tokenizer metadata only, never a model or GPU context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import transformers
from transformers import AutoConfig, AutoTokenizer, GenerationConfig


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="New private compatibility directory")
    args = parser.parse_args()
    if transformers.__version__ != "5.23.0":
        raise ValueError("This compatibility view is pinned to Transformers 5.23.0")
    source = args.model_dir.resolve(strict=True)
    destination = args.out.absolute()
    if destination == source or source in destination.parents:
        raise ValueError("The compatibility view must be outside the canonical checkpoint")
    original = json.loads((source / "config.json").read_bytes())
    if original.get("model_type") != "hy_v3" or original.get("expert_hidden_dim") != 768:
        raise ValueError("Expected the original Hy-Memory 30B-A3B checkpoint config")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    generation = (GenerationConfig.from_pretrained(source, local_files_only=True)
                  if (source / "generation_config.json").exists()
                  else GenerationConfig.from_model_config(config))
    valid_vocabulary = len(tokenizer)
    if not 0 < valid_vocabulary <= config.vocab_size:
        raise ValueError("Invalid real/padded vocabulary relationship")
    suppressed = list(range(valid_vocabulary, config.vocab_size))
    generation.suppress_tokens = sorted(set(generation.suppress_tokens or []) | set(suppressed))
    adapted = dict(original)
    adapted["moe_intermediate_size"] = original["expert_hidden_dim"]
    adapted["experts_implementation"] = "eager"
    destination.mkdir(parents=True, exist_ok=False)
    linked = []
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name in ("config.json", "generation_config.json"):
            continue
        target = path.resolve(strict=True)
        (destination / path.name).symlink_to(target)
        linked.append({"name": path.name, "source": str(target), "bytes": target.stat().st_size})
    (destination / "config.json").write_text(json.dumps(adapted, indent=2) + "\n")
    generation.save_pretrained(destination)
    loaded = AutoConfig.from_pretrained(destination, local_files_only=True)
    assert loaded.moe_intermediate_size == 768
    assert loaded._experts_implementation == "eager"
    assert GenerationConfig.from_pretrained(destination, local_files_only=True).suppress_tokens == generation.suppress_tokens
    report = {
        "schema": "hymemory.transformers-model-view.v1",
        "transformers": transformers.__version__, "model_loaded": False,
        "source": str(source), "view": str(destination),
        "source_config_sha256": sha256(source / "config.json"),
        "source_index_sha256": sha256(source / "model.safetensors.index.json"),
        "config_sha256": sha256(destination / "config.json"),
        "generation_config_sha256": sha256(destination / "generation_config.json"),
        "adaptations": {
            "moe_intermediate_size": {"original": original["moe_intermediate_size"], "reference": 768},
            "experts_implementation": "Explicit eager to match the qualified teacher; avoid default grouped_mm selection",
            "suppress_tokens": {"added": suppressed, "reason": "Padded output rows have no tokenizer token"}},
        "vocabulary_size": valid_vocabulary, "logit_width": config.vocab_size,
        "linked_files": linked,
        "weight_verification": "This metadata-only tool does not hash 60GB again; preserve the separately verified acquisition/borrow manifest with this report."}
    (destination / "compatibility-view.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "linked_files"}))


if __name__ == "__main__":
    main()
