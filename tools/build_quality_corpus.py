#!/usr/bin/env python3
"""Render the frozen fictional SDK writer workload without running a model.

No network, import of upstream Python, current clock, or model dependency is
needed. Inputs and rubric are separate from the model-visible requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def encoded(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode()


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def build(directory: Path) -> dict[str, bytes]:
    inputs = json.loads((directory / "inputs.json").read_bytes())
    provenance = json.loads((directory / "provenance.json").read_bytes())
    rubric = json.loads((directory / "rubric.json").read_bytes())
    templates = {}
    for name, metadata in provenance["prompt_constants"].items():
        raw = (directory / metadata["file"]).read_bytes()
        if digest(raw) != metadata["sha256"] or len(raw) != metadata["bytes"]:
            raise ValueError(f"Upstream prompt bytes changed: {name}")
        templates[name] = raw.decode("utf-8")
    cases = inputs["cases"]
    ids = [case["id"] for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Case IDs must be unique and nonempty")
    if ids != [case["id"] for case in rubric["cases"]]:
        raise ValueError("Input and rubric cases differ")
    requests = []
    request_hashes = []
    for case in cases:
        if case["task"] == "extract":
            prompt = templates["EXTRACT_PROMPT"].format(
                last_messages=case["last_messages"],
                content=json.dumps(case["new_messages"], ensure_ascii=False),
                memory_at=case["memory_at"], current_date=case["current_date"])
            messages = [
                {"role": "system", "content": templates["EXTRACT_SYSTEM_PROMPT"]},
                {"role": "user", "content": prompt}]
        elif case["task"] == "reconcile":
            old = sorted(case["existing_memories"],
                         key=lambda item: item["memory_at"] or "")
            times = {item["memory_at"] for item in case["new_memories"]}
            if len(times) != 1:
                raise ValueError("A single SDK reconcile call uses one new-memory time")
            prompt = templates["RECONCILE_PROMPT"].format(
                existing_memories=json.dumps(old, ensure_ascii=False, indent=2),
                new_memories=json.dumps(case["new_memories"], ensure_ascii=False,
                                        indent=2),
                current_date=case["current_date"], few_shot_section="")
            messages = [{"role": "system", "content": ""},
                        {"role": "user", "content": prompt}]
        else:
            raise ValueError(f"Unknown task: {case['task']}")
        request = {
            "name": case["id"], "messages": messages,
            "max_new_tokens": 2000, "temperature": 0, "top_p": 1,
            "seed": 0, "reasoning_effort": "no_think",
            "reasoning": {"enabled": False}}
        requests.append(request)
        request_hashes.append({
            "id": case["id"], "task": case["task"],
            "canonical_request_sha256": digest(canonical(request)),
            "canonical_messages_sha256": digest(canonical(messages)),
            "message_content_sha256": [digest(m["content"].encode())
                                       for m in messages]})
    request_bytes = encoded(requests)
    source_files = ["inputs.json", "rubric.json", "provenance.json", "README.md"]
    source_files += sorted(str(p.relative_to(directory))
                           for p in (directory / "source-prompts").iterdir()
                           if p.is_file())
    files = [{"file": name, "bytes": len(raw), "sha256": digest(raw)}
             for name in source_files
             for raw in [(directory / name).read_bytes()]]
    files.append({"file": "requests.json", "bytes": len(request_bytes),
                  "sha256": digest(request_bytes)})
    manifest = {
        "schema": "hymemory.sdk-quality-manifest.v1", "cases": len(cases),
        "has_model_outputs": False,
        "canonicalization": "UTF-8 JSON, sorted keys, compact separators; no trailing newline. File SHA values hash exact bytes.",
        "files": files, "requests": request_hashes,
        "frozen_payload_sha256": digest(canonical(files))}
    return {"requests.json": request_bytes, "manifest.json": encoded(manifest)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path,
                        default=Path(__file__).resolve().parents[1] /
                        "tests/quality/sdk-v1")
    parser.add_argument("--check", action="store_true",
                        help="Check the committed rendering without writing")
    args = parser.parse_args()
    outputs = build(args.directory)
    for name, raw in outputs.items():
        path = args.directory / name
        if args.check:
            if not path.is_file() or path.read_bytes() != raw:
                raise SystemExit(f"Frozen rendering differs: {path}")
        else:
            path.write_bytes(raw)
    manifest = json.loads(outputs["manifest.json"])
    print(json.dumps({"cases": manifest["cases"],
                      "frozen_payload_sha256": manifest["frozen_payload_sha256"],
                      "checked": args.check}))


if __name__ == "__main__":
    main()
