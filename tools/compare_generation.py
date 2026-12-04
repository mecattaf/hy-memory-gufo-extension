#!/usr/bin/env python3
"""Check complete native runner outputs against the frozen independent teacher.

This is an output-fidelity gate. It does not score memory quality or speed.
It requires the complete named case set, input/rendered prompt equality,
every generated ID including EOS, and the actual terminal token observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def first_difference(actual: list[int], expected: list[int]) -> int | None:
    for index, (left, right) in enumerate(zip(actual, expected)):
        if left != right:
            return index
    return min(len(actual), len(expected)) if len(actual) != len(expected) else None


def compare(native: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    expected_cases = reference.get("cases", [])
    actual_cases = native.get("cases", [])
    if not expected_cases or not isinstance(expected_cases, list):
        raise ValueError("reference must contain nonempty cases")
    names = [case["name"] for case in expected_cases]
    if len(set(names)) != len(names):
        raise ValueError("reference names must be unique")
    if not isinstance(actual_cases, list):
        raise ValueError("native cases must be an array")
    actual_names = [case.get("name") for case in actual_cases]
    checks = {
        "complete_batch": native.get("status") == "complete",
        "case_count": native.get("case_count") == len(expected_cases)
                      == native.get("completed_cases") == len(actual_cases),
        "case_names_and_order": actual_names == names,
    }
    results = []
    for index, (actual, expected) in enumerate(zip(actual_cases, expected_cases)):
        ids = actual.get("generated_ids", [])
        target = expected["generated_ids"]
        if not target or expected.get("stop_reason") != "eos":
            raise ValueError("reference case must retain a completed EOS sequence")
        observations = actual.get("token_logprobs", [])
        observed_ids = [item.get("token_id") for item in observations]
        terminal_flags = [item.get("terminal") for item in observations]
        local = {
            "complete_case": actual.get("status") == "complete",
            "case_identity": actual.get("case_index") == index
                             and actual.get("name") == expected["name"],
            "input_ids": actual.get("input_ids") == expected["input_ids"],
            "rendered_prompt": actual.get("rendered_prompt") == expected["rendered"],
            "generated_ids_including_eos": ids == target,
            "actual_terminal_eos": actual.get("finish") == "eos"
                                   and bool(ids) and ids[-1] == target[-1]
                                   and observed_ids == ids
                                   and terminal_flags == [False] * (len(ids) - 1) + [True],
            "decoded_output": actual.get("decoded_with_special_tokens") == expected["output"],
        }
        results.append({"name": expected["name"], "checks": local,
                        "status": "pass" if all(local.values()) else "fail",
                        "expected_ids_including_eos": len(target),
                        "actual_ids_including_eos": len(ids),
                        "first_id_difference": first_difference(ids, target)})
    passed = all(checks.values()) and all(row["status"] == "pass" for row in results)
    return {"schema": "hymemory.generation-comparison.v1",
            "status": "pass" if passed else "fail", "batch_checks": checks,
            "scope": "Independent greedy output fidelity; no semantic quality or performance claim",
            "cases": results,
            "reference_generated_ids_including_eos": sum(len(c["generated_ids"]) for c in expected_cases)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw_native = args.native.read_bytes()
    raw_reference = args.reference.read_bytes()
    result = compare(json.loads(raw_native), json.loads(raw_reference))
    result["native_sha256"] = hashlib.sha256(raw_native).hexdigest()
    result["reference_sha256"] = hashlib.sha256(raw_reference).hexdigest()
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"]),
                      "reference_ids_including_eos": result["reference_generated_ids_including_eos"]}))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
