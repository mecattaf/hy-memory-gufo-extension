#!/usr/bin/env python3
"""Capture an independent eager Transformers Hy-Memory reference.

This explicitly adapts the legacy checkpoint's expert width field. It does
not edit weights or the Transformers implementation. The trace records the
original config, adaptation, package versions and implementation digests.
Run with the pinned ROCm PyTorch/Transformers environment on the compute host.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.hy_v3.modeling_hy_v3 import HYV3ForCausalLM


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Limit to named cases")
    parser.add_argument("--max-new-tokens", type=int, help="Override each case's generation limit")
    parser.add_argument("--token-ids", type=Path,
                        help="Trace supplied token IDs instead of the rendered prompt (one selected case)")
    parser.add_argument("--layer-limit", type=int,
                        help="Load and trace only the first N layers for bounded operator qualification")
    parser.add_argument("--trace", action="store_true", help="Write all prompt hidden states and last-row logits")
    parser.add_argument("--trace-detail", type=int, action="append", default=[],
                        help="Also trace operator outputs for this layer index")
    parser.add_argument("--expected-transformers", default="5.23.0")
    args = parser.parse_args()
    if transformers.__version__ != args.expected_transformers:
        raise SystemExit(f"Expected Transformers {args.expected_transformers}, got {transformers.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("ROCm GPU is required for this reference capture")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    source = inspect.getfile(HYV3ForCausalLM)
    original_config = json.loads((args.model_dir / "config.json").read_text())
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    # The checkpoint's expert_hidden_dim is the actual per-expert tensor
    # width. moe_intermediate_size=1536 is a legacy metadata field; the
    # checkpoint tensors, Tencent's converter and vLLM use width 768.
    config.moe_intermediate_size = original_config["expert_hidden_dim"]
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.output_router_logits = False
    if args.layer_limit:
        if not 0 < args.layer_limit <= config.num_hidden_layers:
            raise ValueError("Invalid layer limit")
        config.num_hidden_layers = args.layer_limit
        config.mlp_layer_types = config.mlp_layer_types[:args.layer_limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    model, loading = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=config, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, local_files_only=True,
        attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True,
    )
    model.eval()
    problems = {key: value for key, value in loading.items() if value}
    if args.layer_limit:
        # A bounded layer trace intentionally omits later checkpoint tensors.
        import re
        unexpected = problems.get("unexpected_keys", [])
        unexpected = [key for key in unexpected
                      if not ((match := re.search(r"model\.layers\.(\d+)\.", key))
                              and int(match.group(1)) >= args.layer_limit)]
        problems.pop("unexpected_keys", None)
        if unexpected:
            problems["unexpected_keys"] = unexpected
    if problems:
        raise RuntimeError(f"Reference checkpoint did not load exactly: {problems}")
    torch.cuda.synchronize()
    provenance = {
        "model": "tencent/Hy-Memory-30B-A3B",
        "revision": "64a460a94d5498b7316fb02395c72d01c47a7347",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "modeling_source_sha256": sha256(Path(source)),
        "config_sha256": sha256(args.model_dir / "config.json"),
        "adaptation": {"moe_intermediate_size": {
            "original": original_config["moe_intermediate_size"],
            "reference": config.moe_intermediate_size,
            "reason": "Match actual expert_hidden_dim/checkpoint tensor width"}},
        "arithmetic": "Unmodified Transformers eager HYV3; BF16 activations/head and sequential routed accumulation, FP32 router and configured routed-plus-shared addition",
        "loading": loading, "load_seconds": time.monotonic() - started,
        "device": torch.cuda.get_device_name(),
        "vocabulary_size": len(tokenizer), "logit_width": config.vocab_size,
        "layer_limit": args.layer_limit, "trace_instrumented": args.trace,
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    cases = json.loads(args.cases.read_text())
    summaries = []
    for case in cases:
        name = case["name"]
        if args.case and name not in args.case:
            continue
        destination = args.out / name
        destination.mkdir(exist_ok=True)
        rendered = tokenizer.apply_chat_template(
            case["messages"], tokenize=False, add_generation_prompt=True,
            reasoning_effort=case.get("reasoning_effort", "no_think"))
        input_ids = tokenizer.encode(rendered, add_special_tokens=False)
        if args.token_ids:
            if not args.case or len(args.case) != 1:
                raise ValueError("--token-ids requires exactly one --case")
            supplied = json.loads(args.token_ids.read_text())
            input_ids = supplied if isinstance(supplied, list) else supplied["ids"]
        (destination / "input.json").write_text(json.dumps({
            "messages": case["messages"], "rendered": rendered,
            "reasoning_effort": case.get("reasoning_effort", "no_think"),
            "ids": input_ids}, ensure_ascii=False, indent=2) + "\n")
        ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        trace = {}
        hooks = []
        if args.trace:
            def save(name, head_major=False, input_value=False, tuple_index=0):
                def hook(module, inputs, output):
                    value = inputs[0] if input_value else output
                    value = value[tuple_index] if isinstance(value, tuple) else value
                    if head_major:
                        value = value.transpose(1, 2).contiguous()
                        value = value.reshape(value.shape[0], value.shape[1], -1)
                    trace[name] = value.detach().to("cpu", torch.float32).reshape(-1, value.shape[-1]).numpy()
                return hook
            for index, layer in enumerate(model.model.layers):
                hooks.append(layer.register_forward_hook(save(f"text.block.{index}")))
                if index not in args.trace_detail:
                    continue
                prefix = f"text.block.{index}."
                attention = layer.self_attn
                for module, name, head_major in [
                    (layer.input_layernorm, "norm1", False),
                    (attention.q_proj, "query", False),
                    (attention.k_proj, "key", False),
                    (attention.v_proj, "value", False),
                    (attention.q_norm, "query.norm", True),
                    (attention.k_norm, "key.norm", True),
                    (attention.o_proj, "attention.out", False),
                    (layer.post_attention_layernorm, "norm2", False),
                    (layer.mlp, "mlp.out", False),
                ]:
                    hooks.append(module.register_forward_hook(save(prefix + name, head_major)))
                hooks.append(attention.o_proj.register_forward_hook(save(prefix + "attention", input_value=True)))
                hooks.append(layer.post_attention_layernorm.register_forward_hook(save(prefix + "mid", input_value=True)))
                if hasattr(layer.mlp, "gate"):
                    for part, position in [("router.logits", 0), ("router.weights", 1), ("router.ids", 2)]:
                        hooks.append(layer.mlp.gate.register_forward_hook(save(prefix + part, tuple_index=position)))
            hooks.append(model.model.norm.register_forward_hook(save("text.final")))
        with torch.inference_mode():
            t0 = time.monotonic()
            if args.trace:
                trace["text.embedding"] = model.model.embed_tokens(ids).detach().float().cpu().reshape(-1, config.hidden_size).numpy()
            output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            prefill_seconds = time.monotonic() - t0
            for hook in hooks:
                hook.remove()
            if args.trace:
                trace["text.logits"] = output.logits[0, -1:].float().cpu().numpy()
                for stage, values in trace.items():
                    np.asarray(values, dtype="<f4").tofile(destination / f"{stage}.f32")
                (destination / "trace.json").write_text(json.dumps({
                    key: {"rows": value.shape[0], "width": value.shape[1],
                          "sha256": sha256(destination / f"{key}.f32")}
                    for key, value in trace.items()}, indent=2) + "\n")
            generated = []
            eos = config.eos_token_id
            stop_ids = [eos] if isinstance(eos, int) else eos
            limit = args.max_new_tokens or case.get("max_new_tokens", 256)
            t1 = time.monotonic()
            for index in range(limit):
                # The checkpoint has padded output rows which have no token.
                logits = output.logits[0, -1, :len(tokenizer)]
                token = int(logits.argmax())
                generated.append(token)
                if token in stop_ids:
                    break
                if index + 1 == limit:
                    break
                output = model(input_ids=torch.tensor([[token]], device="cuda"),
                               past_key_values=output.past_key_values,
                               use_cache=True, logits_to_keep=1)
            torch.cuda.synchronize()
            decode_seconds = time.monotonic() - t1
        result = {
            "name": name, "input_ids": input_ids, "generated_ids": generated,
            "output": tokenizer.decode(generated, skip_special_tokens=False),
            "output_text": tokenizer.decode(generated, skip_special_tokens=True),
            "stop_reason": "eos" if generated[-1] in stop_ids else "length",
            "prefill_seconds": prefill_seconds, "decode_seconds": decode_seconds,
            "max_new_tokens": limit, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
        (destination / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        summaries.append({key: value for key, value in result.items()
                          if key not in ("input_ids", "generated_ids", "output", "output_text")})
        print(json.dumps({"name": name, "generated": len(generated),
                          "stop_reason": result["stop_reason"], "output": result["output_text"]}), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
