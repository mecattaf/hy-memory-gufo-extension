#!/usr/bin/env python3
"""Compare immutable raw native/teacher captures without choosing a tolerance.

Run on the inference host, where NumPy is part of the pinned reference
environment. Every numerical metric uses float64 arithmetic; input bytes are
read from their recorded BF16/FP32 files, without recalculating the teacher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_metadata(directory: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    stages: dict[str, dict[str, Any]] = {}
    for item in report.get("stages", []):
        stages[item["name"]] = dict(item)
    trace_path = directory / "trace.json"
    if trace_path.exists():
        trace = json.loads(trace_path.read_text())
        for name, metadata in trace.items():
            if isinstance(metadata, dict) and "rows" in metadata and "width" in metadata:
                entry = stages.setdefault(name, {})
                for key, value in metadata.items():
                    entry.setdefault(key, value)
    for name in ("text.embedding", "text.logits"):
        if name in stages:
            continue
        if name == "text.logits":
            rows, width = report.get("logits_rows"), report.get("logits_width")
        else:
            ids = report.get("input_ids", [])
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            rows, width = len(ids) or None, report.get("hidden_size", 2048)
        if rows and width:
            stages[name] = {"rows": rows, "width": width}
    for name, metadata in stages.items():
        if "file" not in metadata:
            choices = [directory / f"{name}.{suffix}" for suffix in ("bf16", "f32")]
            found = [path for path in choices if path.is_file()]
            if len(found) == 1:
                metadata["file"] = found[0].name
        if "dtype" not in metadata and "file" in metadata:
            metadata["dtype"] = Path(metadata["file"]).suffix[1:].upper()
    return report, stages


def stage_key(name: str) -> tuple[int, int, str]:
    if name == "text.embedding":
        return (0, 0, name)
    if name.startswith("text.block."):
        parts = name.split(".")
        try:
            index = int(parts[2])
        except ValueError:
            return (3, 0, name)
        sequence = ["norm1", "query", "key", "value", "query.norm", "key.norm",
                    "query.rope", "key.rope", "key.cached", "value.cached",
                    "attention.scores", "attention.softmax",
                    "attention.probabilities", "attention", "attention.out", "mid",
                    "norm2", "router.logits", "router.weights", "router.ids",
                    "mlp.routed", "mlp.shared", "mlp.out", ""]
        suffix = ".".join(parts[3:])
        order = sequence.index(suffix) if suffix in sequence else len(sequence) - 1
        return (1, index * 100 + order, name)
    if name == "text.final":
        return (2, 0, name)
    if name == "text.logits":
        return (2, 1, name)
    return (3, 0, name)


class RawStage:
    def __init__(self, directory: Path, metadata: dict[str, Any]):
        self.path = directory / metadata["file"]
        if self.path.parent.resolve() != directory.resolve():
            raise ValueError(f"stage filename must be directly inside capture directory: {self.path}")
        self.rows = int(metadata["rows"])
        self.width = int(metadata["width"])
        self.dtype = str(metadata.get("dtype", self.path.suffix[1:])).upper()
        if self.rows <= 0 or self.width <= 0:
            raise ValueError(f"empty recorded stage: {self.path}")
        if self.dtype in {"BF16", "BFLOAT16", "TORCH.BFLOAT16"}:
            dtype, self.bf16 = "<u2", True
        elif self.dtype in {"F32", "FLOAT32", "FP32", "TORCH.FLOAT32"}:
            dtype, self.bf16 = "<f4", False
        elif self.dtype in {"U32", "UINT32"}:
            dtype, self.bf16 = "<u4", False
        else:
            raise ValueError(f"unsupported capture dtype {self.dtype}")
        expected = self.rows * self.width * np.dtype(dtype).itemsize
        if self.path.stat().st_size != expected:
            raise ValueError(f"{self.path}: expected {expected} bytes from recorded dimensions")
        self.data = np.memmap(self.path, mode="r", dtype=dtype, shape=(self.rows, self.width))
        self.digest = sha256(self.path)
        if "sha256" in metadata and self.digest != metadata["sha256"]:
            raise ValueError(f"recorded stage digest mismatch: {self.path}")

    def values(self, start: int, stop: int, row_offset: int = 0) -> np.ndarray:
        raw = self.data[row_offset:].reshape(-1)[start:stop]
        if self.bf16:
            return (raw.astype(np.uint32) << 16).view(np.float32)
        if self.dtype in {"U32", "UINT32"}:
            if np.any(raw > 1 << 24):
                raise ValueError("integer diagnostic exceeds exact float32 integer range")
            return raw.astype(np.float32)
        return np.asarray(raw)


def compare_values(native: RawStage, reference: RawStage, *, logits: bool) -> dict[str, Any]:
    if native.width != reference.width:
        raise ValueError("capture widths differ")
    native_offset, reference_offset = 0, 0
    alignment = "identical rows"
    if native.rows != reference.rows:
        if not logits or min(native.rows, reference.rows) != 1:
            raise ValueError("capture row counts differ")
        native_offset, reference_offset = native.rows - 1, reference.rows - 1
        alignment = "last row; one capture requested only last-token logits"
    rows = min(native.rows, reference.rows)
    count = rows * native.width
    numeric_mismatches = bitwise_mismatches = finite_count = 0
    nonfinite_native = nonfinite_reference = 0
    error_squares = native_squares = reference_squares = dot = absolute_sum = 0.0
    maximum = 0.0
    first_mismatch: dict[str, Any] | None = None
    for start in range(0, count, 1 << 18):
        stop = min(count, start + (1 << 18))
        a = native.values(start, stop, native_offset)
        b = reference.values(start, stop, reference_offset)
        finite_a, finite_b = np.isfinite(a), np.isfinite(b)
        finite = finite_a & finite_b
        nonfinite_native += int(np.count_nonzero(~finite_a))
        nonfinite_reference += int(np.count_nonzero(~finite_b))
        unequal = a != b
        different_bits = a.view(np.uint32) != b.view(np.uint32)
        numeric_mismatches += int(np.count_nonzero(unequal))
        bitwise_mismatches += int(np.count_nonzero(different_bits))
        if first_mismatch is None and np.any(different_bits):
            index = int(np.flatnonzero(different_bits)[0])
            offset = start + index
            first_mismatch = {
                "row": offset // native.width,
                "column": offset % native.width,
                "native_f32_bits": f"{int(a.view(np.uint32)[index]):08x}",
                "reference_f32_bits": f"{int(b.view(np.uint32)[index]):08x}",
                "native": float(a[index]) if finite_a[index] else str(a[index]),
                "reference": float(b[index]) if finite_b[index] else str(b[index]),
            }
        a64, b64 = a[finite].astype(np.float64), b[finite].astype(np.float64)
        difference = a64 - b64
        finite_count += len(a64)
        if len(a64):
            maximum = max(maximum, float(np.max(np.abs(difference))))
        absolute_sum += float(np.sum(np.abs(difference)))
        error_squares += float(np.dot(difference, difference))
        native_squares += float(np.dot(a64, a64))
        reference_squares += float(np.dot(b64, b64))
        dot += float(np.dot(a64, b64))
    if reference_squares:
        relative_l2 = math.sqrt(error_squares / reference_squares)
    else:
        relative_l2 = 0.0 if not error_squares else None
    denominator = math.sqrt(native_squares * reference_squares)
    cosine = dot / denominator if denominator else (1.0 if not native_squares and not reference_squares else None)
    return {
        "native_shape": [native.rows, native.width],
        "reference_shape": [reference.rows, reference.width],
        "compared_shape": [rows, native.width],
        "alignment": alignment,
        "native_sha256": native.digest,
        "reference_sha256": reference.digest,
        "elements": count,
        "numeric_mismatches": numeric_mismatches,
        "bitwise_f32_mismatches": bitwise_mismatches,
        "nonfinite_native": nonfinite_native,
        "nonfinite_reference": nonfinite_reference,
        "finite_pair_elements": finite_count,
        "max_abs_finite": maximum,
        "mean_abs_finite": absolute_sum / finite_count if finite_count else None,
        "relative_l2_finite": relative_l2,
        "cosine_finite": cosine,
        "first_bitwise_mismatch": first_mismatch,
    }


def compare_logits(native: RawStage, reference: RawStage, top_k: int,
                   vocabulary_limit: int | None) -> dict[str, Any]:
    rows = min(native.rows, reference.rows)
    if native.rows != reference.rows and rows != 1:
        raise ValueError("cannot align logits rows")
    width = native.width
    limit = vocabulary_limit or width
    if limit <= 0 or limit > width:
        raise ValueError("vocabulary limit exceeds recorded logits width")
    if top_k <= 0 or top_k > limit:
        raise ValueError("top-k exceeds compared vocabulary")
    top1_equal = topk_equal = 0
    kl_sum, kl_max = 0.0, -math.inf
    per_row = []
    for row in range(rows):
        a = native.values((row + native.rows - rows) * width,
                          (row + native.rows - rows + 1) * width)[:limit].astype(np.float64)
        b = reference.values((row + reference.rows - rows) * width,
                             (row + reference.rows - rows + 1) * width)[:limit].astype(np.float64)
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            per_row.append({"row": row, "error": "nonfinite logits; probability metrics undefined"})
            continue
        # Stable lexicographic sorting breaks exact ties by lowest token ID,
        # matching ordinary greedy argmax and keeping top-k reproducible.
        ids = np.arange(limit)
        a_ids = np.lexsort((ids, -a))[:top_k]
        b_ids = np.lexsort((ids, -b))[:top_k]
        a_shift, b_shift = a - np.max(a), b - np.max(b)
        a_logp = a_shift - math.log(float(np.sum(np.exp(a_shift))))
        b_logp = b_shift - math.log(float(np.sum(np.exp(b_shift))))
        kl = float(np.sum(np.exp(b_logp) * (b_logp - a_logp)))
        # Raw floating-point KL may be slightly negative when distributions
        # are numerically identical. Preserve the measured value verbatim.
        kl_sum += kl
        kl_max = max(kl_max, kl)
        top1_equal += int(a_ids[0] == b_ids[0])
        topk_equal += int(np.array_equal(a_ids, b_ids))
        per_row.append({
            "row": row,
            "native_top1": int(a_ids[0]),
            "reference_top1": int(b_ids[0]),
            "native_top_k": a_ids.tolist(),
            "reference_top_k": b_ids.tolist(),
            "top_k_set_overlap": len(set(a_ids.tolist()) & set(b_ids.tolist())),
            "kl_reference_to_native_nats": kl,
        })
    valid_rows = sum("error" not in item for item in per_row)
    return {
        "compared_vocabulary": limit,
        "padded_logits_excluded": width - limit,
        "top_k": top_k,
        "rows": rows,
        "finite_rows": valid_rows,
        "top1_equal_rows": top1_equal,
        "top_k_identical_order_rows": topk_equal,
        "mean_kl_reference_to_native_nats": kl_sum / valid_rows if valid_rows else None,
        "max_kl_reference_to_native_nats": kl_max if valid_rows else None,
        "per_row": per_row,
    }


def compare_routing(native_directory: Path, reference_directory: Path,
                    native_stages: dict[str, dict[str, Any]],
                    reference_stages: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for name in sorted(native_stages.keys() & reference_stages.keys(), key=stage_key):
        if not name.endswith(".router.ids"):
            continue
        weights_name = name.removesuffix("ids") + "weights"
        if weights_name not in native_stages or weights_name not in reference_stages:
            continue
        ni = RawStage(native_directory, native_stages[name])
        ri = RawStage(reference_directory, reference_stages[name])
        nw = RawStage(native_directory, native_stages[weights_name])
        rw = RawStage(reference_directory, reference_stages[weights_name])
        shape = (ni.rows, ni.width)
        if any((stage.rows, stage.width) != shape for stage in (ri, nw, rw)):
            raise ValueError("router IDs and weights have different recorded dimensions")
        count = ni.rows * ni.width
        a_ids = ni.values(0, count).reshape(shape)
        b_ids = ri.values(0, count).reshape(shape)
        a_weights = nw.values(0, count).reshape(shape)
        b_weights = rw.values(0, count).reshape(shape)
        a_order, b_order = np.argsort(a_ids, axis=1), np.argsort(b_ids, axis=1)
        a_sorted = np.take_along_axis(a_ids, a_order, axis=1)
        b_sorted = np.take_along_axis(b_ids, b_order, axis=1)
        same_sets = np.all(a_sorted == b_sorted, axis=1)
        a_canonical = np.take_along_axis(a_weights, a_order, axis=1)
        b_canonical = np.take_along_axis(b_weights, b_order, axis=1)
        unequal = a_canonical != b_canonical
        valid = np.repeat(same_sets[:, None], ni.width, axis=1)
        difference = np.abs(a_canonical.astype(np.float64) - b_canonical.astype(np.float64))
        result.append({
            "name": name.removesuffix(".ids"),
            "rows": ni.rows,
            "selected_expert_sets_equal_rows": int(np.count_nonzero(same_sets)),
            "selected_expert_order_equal_rows": int(np.count_nonzero(np.all(a_ids == b_ids, axis=1))),
            "aligned_weight_comparisons": int(np.count_nonzero(valid)),
            "aligned_weight_mismatches": int(np.count_nonzero(unequal & valid)),
            "aligned_weight_max_abs": float(np.max(difference[valid])) if np.any(valid) else None,
            "notes": "Weights compare by expert ID; raw positional metrics remain in stages.",
        })
    return result


def verify_forced_history(native: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any] | None:
    fields = ("prompt_input_ids", "decode_prefix_ids", "start_position")
    if not any(field in report for report in (native, reference) for field in fields):
        return None
    for field in fields:
        if field not in native or field not in reference or native[field] != reference[field]:
            raise ValueError(f"forced decode history differs or is missing: {field}")
    prompt, prefix = native["prompt_input_ids"], native["decode_prefix_ids"]
    if not isinstance(prompt, list) or not prompt or not isinstance(prefix, list) or not prefix:
        raise ValueError("forced decode history must contain nonempty prompt and prefix IDs")
    if native["start_position"] != len(prompt) + len(prefix) - 1:
        raise ValueError("forced decode history has inconsistent cache position")
    for report in (native, reference):
        if report.get("input_ids") != [prefix[-1]]:
            raise ValueError("captured input token differs from the forced prefix's last ID")
    return {"matched": True, "prompt_tokens": len(prompt),
            "decode_prefix_tokens": len(prefix), "start_position": native["start_position"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--vocabulary-limit", type=int,
                        help="exclude padded head rows for probability/top-token metrics only")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing existing comparison output")
    native_report, native_stages = load_metadata(args.native)
    reference_report, reference_stages = load_metadata(args.reference)
    native_ids, reference_ids = native_report.get("input_ids"), reference_report.get("input_ids")
    if native_ids and isinstance(native_ids[0], list):
        native_ids = native_ids[0]
    if reference_ids and isinstance(reference_ids[0], list):
        reference_ids = reference_ids[0]
    if native_ids is not None and reference_ids is not None and native_ids != reference_ids:
        raise SystemExit("input-ID vectors differ; refusing a mismatched-prompt comparison")
    forced_history = verify_forced_history(native_report, reference_report)
    common = sorted(native_stages.keys() & reference_stages.keys(), key=stage_key)
    if not common:
        raise SystemExit("no recorded stages in common")
    result: dict[str, Any] = {
        "schema": "hymemory.forward-comparison.v1",
        "status": "measured",
        "acceptance_threshold": None,
        "notes": "Objective metrics only; this tool does not decide numerical qualification.",
        "native_capture_status": native_report.get("status"),
        "reference_capture_status": reference_report.get("status"),
        "input_ids_match": native_ids == reference_ids if native_ids is not None and reference_ids is not None else None,
        "forced_decode_history": forced_history,
        "native_only_stages": sorted(native_stages.keys() - reference_stages.keys(), key=stage_key),
        "reference_only_stages": sorted(reference_stages.keys() - native_stages.keys(), key=stage_key),
        "first_bitwise_mismatching_stage": None,
        "stages": [],
    }
    for name in common:
        a = RawStage(args.native, native_stages[name])
        b = RawStage(args.reference, reference_stages[name])
        metrics = compare_values(a, b, logits=name == "text.logits")
        metrics["name"] = name
        if metrics["bitwise_f32_mismatches"] and result["first_bitwise_mismatching_stage"] is None:
            result["first_bitwise_mismatching_stage"] = name
        if name == "text.logits":
            metrics["distribution"] = compare_logits(a, b, args.top_k, args.vocabulary_limit)
        result["stages"].append(metrics)
    result["routing"] = compare_routing(args.native, args.reference, native_stages, reference_stages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        "output": str(args.output),
        "compared_stages": len(common),
        "first_bitwise_mismatching_stage": result["first_bitwise_mismatching_stage"],
    }))


if __name__ == "__main__":
    main()
