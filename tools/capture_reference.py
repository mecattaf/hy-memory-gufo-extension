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
import transformers.models.hy_v3.modeling_hy_v3 as hy_v3_module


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
    parser.add_argument("--decode-prefix-ids", type=Path,
                        help="Force these full-reference generated IDs into a cache; observe only the final one-query forward")
    parser.add_argument("--layer-limit", type=int,
                        help="Load and trace only the first N layers for bounded operator qualification")
    parser.add_argument("--logits-to-keep", type=int,
                        help="Keep only the last N prompt logits (0 keeps every row; default: all traced rows)")
    parser.add_argument("--trace", action="store_true", help="Write all prompt hidden states and last-row logits")
    parser.add_argument("--trace-detail", type=int, action="append", default=[],
                        help="Also trace operator outputs for this layer index")
    parser.add_argument("--trace-query-rows",
                        help="Comma-separated token rows for detail traces; post-layer/final/logits remain full")
    parser.add_argument("--trace-full-stages", default="",
                        help="Comma-separated detail stage names exempt from query-row selection")
    parser.add_argument("--expected-transformers", default="5.23.0")
    parser.add_argument("--expected-modeling-sha256",
                        default="be3ad5370ee840e56c1943331f223403eb9bc89f67d959481b59e03834dddfc8")
    args = parser.parse_args()
    full_stages = set(filter(None, args.trace_full_stages.split(",")))
    if args.logits_to_keep is not None and args.logits_to_keep < 0:
        raise ValueError("--logits-to-keep must be nonnegative")
    selected_rows = None
    if args.trace_query_rows is not None:
        selected_rows = [int(value) for value in args.trace_query_rows.split(",")]
        if not selected_rows or min(selected_rows) < 0 or len(set(selected_rows)) != len(selected_rows):
            raise ValueError("--trace-query-rows requires unique nonnegative rows")
    if transformers.__version__ != args.expected_transformers:
        raise SystemExit(f"Expected Transformers {args.expected_transformers}, got {transformers.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("ROCm GPU is required for this reference capture")
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.preferred_blas_library("cublaslt")
    source = inspect.getfile(HYV3ForCausalLM)
    if sha256(Path(source)) != args.expected_modeling_sha256:
        raise SystemExit("The installed HYV3 implementation differs from the pinned reference source")
    original_config = json.loads((args.model_dir / "config.json").read_text())
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    # The checkpoint's expert_hidden_dim is the actual per-expert tensor
    # width. moe_intermediate_size=1536 is a legacy metadata field; the
    # checkpoint tensors, Tencent's converter and vLLM use width 768.
    config.moe_intermediate_size = original_config["expert_hidden_dim"]
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.output_router_logits = False
    checkpoint = args.model_dir
    if args.layer_limit:
        if not 0 < args.layer_limit <= config.num_hidden_layers:
            raise ValueError("Invalid layer limit")
        config.num_hidden_layers = args.layer_limit
        config.mlp_layer_types = config.mlp_layer_types[:args.layer_limit]
        # A private index view permits bounded qualification while later
        # shards are still being acquired. Every selected tensor comes from
        # an unchanged original shard; the original config is retained on
        # disk and only the in-memory layer count/width are adapted.
        import re
        index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
        filtered = {}
        for key, shard in index["weight_map"].items():
            match = re.search(r"model\.layers\.(\d+)\.", key)
            if not match or int(match.group(1)) < args.layer_limit:
                filtered[key] = shard
        checkpoint = args.out / "checkpoint-view"
        checkpoint.mkdir(parents=True, exist_ok=True)
        for name in sorted(set(filtered.values()) | {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}):
            original = (args.model_dir / name).resolve(strict=True)
            link = checkpoint / name
            if not link.exists():
                link.symlink_to(original)
        (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {}, "weight_map": filtered}, indent=2) + "\n")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "capture_reference.py").write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    model, loading = AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="eager", experts_implementation="eager",
        output_loading_info=True,
    )
    model.to("cuda:0")
    model.eval()
    problems = {key: value for key, value in loading.items() if value}
    omitted_layer_keys = []
    if args.layer_limit:
        # A bounded layer trace intentionally omits later checkpoint tensors.
        import re
        unexpected = problems.get("unexpected_keys", [])
        omitted_layer_keys = [key for key in unexpected
                              if (match := re.search(r"model\.layers\.(\d+)\.", key))
                              and int(match.group(1)) >= args.layer_limit]
        unexpected = [key for key in unexpected if key not in set(omitted_layer_keys)]
        problems.pop("unexpected_keys", None)
        if unexpected:
            problems["unexpected_keys"] = unexpected
    if problems:
        raise RuntimeError(f"Reference checkpoint did not load exactly: {problems}")
    loading = {key: sorted(value) if isinstance(value, set) else value
               for key, value in loading.items()}
    if args.layer_limit:
        loading["unexpected_keys"] = unexpected
    torch.cuda.synchronize()
    def elements_by_dtype(tensors):
        counts = {}
        for tensor in tensors:
            key = str(tensor.dtype)
            counts[key] = counts.get(key, 0) + tensor.numel()
        return counts
    provenance = {
        "model": "tencent/Hy-Memory-30B-A3B",
        "revision": "64a460a94d5498b7316fb02395c72d01c47a7347",
        "torch": torch.__version__, "transformers": transformers.__version__,
        "modeling_source_sha256": sha256(Path(source)),
        "capture_script_sha256": sha256(Path(__file__)),
        "config_sha256": sha256(args.model_dir / "config.json"),
        "adaptation": {"moe_intermediate_size": {
            "original": original_config["moe_intermediate_size"],
            "reference": config.moe_intermediate_size,
            "reason": "Match actual expert_hidden_dim/checkpoint tensor width"}},
        "arithmetic": "Unmodified Transformers eager HYV3; BF16 activations/head and sequential routed accumulation, FP32 router and configured routed-plus-shared addition",
        "backend_options": {
            "preferred_blas_library": str(torch.backends.cuda.preferred_blas_library()),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        },
        "loading": loading, "load_seconds": time.monotonic() - started,
        "device": torch.cuda.get_device_name(),
        "parameter_elements_by_dtype": elements_by_dtype(model.parameters()),
        "buffer_elements_by_dtype": elements_by_dtype(model.buffers()),
        "vocabulary_size": len(tokenizer), "logit_width": config.vocab_size,
        "layer_limit": args.layer_limit, "trace_instrumented": args.trace,
        "trace_query_rows": selected_rows,
        "trace_full_stages": sorted(full_stages),
        "logits_to_keep": args.logits_to_keep,
        "omitted_later_layer_keys": sorted(omitted_layer_keys),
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
        rendered_ids = input_ids
        if args.token_ids:
            if not args.case or len(args.case) != 1:
                raise ValueError("--token-ids requires exactly one --case")
            supplied = json.loads(args.token_ids.read_text())
            input_ids = supplied if isinstance(supplied, list) else supplied["ids"]
        prompt_input_ids = input_ids
        decode_prefix_ids = None
        past_key_values = None
        warm_seconds = 0.0
        if args.decode_prefix_ids or "decode_prefix_ids" in case:
            if args.decode_prefix_ids and (not args.case or len(args.case) != 1):
                raise ValueError("--decode-prefix-ids requires exactly one --case")
            supplied = (json.loads(args.decode_prefix_ids.read_text())
                        if args.decode_prefix_ids else case["decode_prefix_ids"])
            decode_prefix_ids = supplied if isinstance(supplied, list) else supplied["ids"]
            if (not decode_prefix_ids or
                any(type(token) is not int or not 0 <= token < len(tokenizer)
                    for token in decode_prefix_ids)):
                raise ValueError("The forced prefix must contain valid tokenizer IDs")
            # Warm the full prompt, then prefix tokens 0..N-2. Only token
            # N-1 is observed below, at absolute position prompt_len+N-1;
            # its logits predict generated index N. Prefix IDs are inputs
            # from a separately frozen full-model reference, even for an
            # explicitly bounded layer trace. Do not let a bounded model's
            # greedy choices alter those inputs.
            warm_started = time.monotonic()
            with torch.inference_mode():
                warm = model(input_ids=torch.tensor([prompt_input_ids],
                             dtype=torch.long, device="cuda"),
                             use_cache=True, logits_to_keep=1)
                for token in decode_prefix_ids[:-1]:
                    warm = model(input_ids=torch.tensor([[token]],
                                 dtype=torch.long, device="cuda"),
                                 past_key_values=warm.past_key_values,
                                 use_cache=True, logits_to_keep=1)
                past_key_values = warm.past_key_values
            torch.cuda.synchronize()
            warm_seconds = time.monotonic() - warm_started
            input_ids = [decode_prefix_ids[-1]]
        input_record = {
            "messages": case["messages"], "rendered": rendered,
            "reasoning_effort": case.get("reasoning_effort", "no_think"),
            "ids": input_ids, "token_ids_override": bool(args.token_ids),
            "rendered_ids": rendered_ids}
        if decode_prefix_ids is not None:
            input_record.update({"prompt_input_ids": prompt_input_ids,
                                 "decode_prefix_ids": decode_prefix_ids,
                                 "decode_prefix_source_sha256": sha256(args.decode_prefix_ids or args.cases),
                                 "decode_prefix_provenance": case.get("decode_prefix_provenance"),
                                 "captured_position": len(prompt_input_ids) + len(decode_prefix_ids) - 1,
                                 "start_position": len(prompt_input_ids) + len(decode_prefix_ids) - 1,
                                 "generated_index_to_predict": len(decode_prefix_ids)})
        (destination / "input.json").write_text(json.dumps(input_record, ensure_ascii=False, indent=2) + "\n")
        ids = torch.tensor([input_ids], dtype=torch.long, device="cuda")
        if selected_rows is not None and max(selected_rows) >= len(input_ids):
            raise ValueError("A selected trace row exceeds the input length")
        row_indices = (torch.tensor(selected_rows, dtype=torch.long, device="cuda")
                       if selected_rows is not None else None)
        trace = {}
        source_dtypes = {}
        hooks = []
        restore_functions = []
        if args.trace:
            active_layer = [None]
            def snapshot(stage, value, head_major=False, select_rows=True):
                source_dtypes[stage] = str(value.dtype)
                if head_major:
                    value = value.transpose(1, 2).contiguous()
                    value = value.reshape(value.shape[0], value.shape[1], -1)
                # Selection observes already-computed tensors; it does not
                # change the model inputs, outputs, or any attention math.
                # Attention matrices remain [head, selected-query, key];
                # normal operator outputs remain token-major.
                if select_rows and row_indices is not None and stage not in full_stages:
                    value = value.index_select(-2, row_indices)
                trace[stage] = value.detach().to("cpu", torch.float32).reshape(-1, value.shape[-1]).numpy()
            def save(name, head_major=False, input_value=False, tuple_index=0,
                     select_rows=True):
                def hook(module, inputs, output):
                    value = inputs[0] if input_value else output
                    value = value[tuple_index] if isinstance(value, tuple) else value
                    snapshot(name, value, head_major, select_rows)
                return hook
            # Observation-only wrappers preserve every argument and return
            # the original tensors. They expose intermediates already
            # computed by the pinned implementation, rather than recreating
            # an alternate attention formula for the reference.
            original_rope = hy_v3_module.apply_rotary_pos_emb
            original_attention = hy_v3_module.eager_attention_forward
            original_softmax = torch.nn.functional.softmax
            def observe_rope(*values, **kwargs):
                result = original_rope(*values, **kwargs)
                index = active_layer[0]
                if index in args.trace_detail:
                    snapshot(f"text.block.{index}.query.rope", result[0], True)
                    snapshot(f"text.block.{index}.key.rope", result[1], True)
                return result
            def observe_softmax(input, *values, **kwargs):
                result = original_softmax(input, *values, **kwargs)
                index = active_layer[0]
                if index in args.trace_detail:
                    snapshot(f"text.block.{index}.attention.scores", input)
                    snapshot(f"text.block.{index}.attention.softmax", result)
                return result
            def observe_attention(module, *values, **kwargs):
                index = module.layer_idx
                if index in args.trace_detail:
                    # Explicit full-stage requests can also observe the
                    # prefill cache presented to eager attention. The
                    # original tensors and call remain unchanged.
                    for kind, position in [("key", 1), ("value", 2)]:
                        stage = f"text.block.{index}.{kind}.cached"
                        if decode_prefix_ids is not None or stage in full_stages:
                            snapshot(stage, values[position], True,
                                     select_rows=False)
                result = original_attention(module, *values, **kwargs)
                if index in args.trace_detail:
                    snapshot(f"text.block.{index}.attention.probabilities", result[1])
                return result
            hy_v3_module.apply_rotary_pos_emb = observe_rope
            hy_v3_module.eager_attention_forward = observe_attention
            torch.nn.functional.softmax = observe_softmax
            restore_functions = [
                (hy_v3_module, "apply_rotary_pos_emb", original_rope),
                (hy_v3_module, "eager_attention_forward", original_attention),
                (torch.nn.functional, "softmax", original_softmax),
            ]
            for index, layer in enumerate(model.model.layers):
                hooks.append(layer.register_forward_hook(save(f"text.block.{index}", select_rows=False)))
                def set_active(module, inputs, index=index):
                    active_layer[0] = index
                hooks.append(layer.self_attn.register_forward_pre_hook(set_active))
                if index not in args.trace_detail:
                    continue
                prefix = f"text.block.{index}."
                attention = layer.self_attn
                for module, stage_name, head_major in [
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
                    hooks.append(module.register_forward_hook(save(prefix + stage_name, head_major)))
                hooks.append(attention.o_proj.register_forward_hook(save(prefix + "attention", input_value=True)))
                hooks.append(layer.post_attention_layernorm.register_forward_hook(save(prefix + "mid", input_value=True)))
                if hasattr(layer.mlp, "gate"):
                    hooks.append(layer.mlp.experts.register_forward_hook(save(prefix + "mlp.routed")))
                    hooks.append(layer.mlp.shared_experts.register_forward_hook(save(prefix + "mlp.shared")))
                    for part, position in [("router.logits", 0), ("router.weights", 1), ("router.ids", 2)]:
                        hooks.append(layer.mlp.gate.register_forward_hook(save(prefix + part, tuple_index=position)))
            hooks.append(model.model.norm.register_forward_hook(save("text.final", select_rows=False)))
        with torch.inference_mode():
            t0 = time.monotonic()
            if args.trace:
                trace["text.embedding"] = model.model.embed_tokens(ids).detach().float().cpu().reshape(-1, config.hidden_size).numpy()
                trace["text.rope.inv_freq"] = model.model.rotary_emb.inv_freq.detach().float().cpu().reshape(1, -1).numpy()
                source_dtypes["text.rope.inv_freq"] = str(model.model.rotary_emb.inv_freq.dtype)
            try:
                kept_logits = args.logits_to_keep if args.logits_to_keep is not None else (0 if args.trace else 1)
                model_kwargs = {"input_ids": ids, "use_cache": True,
                                "logits_to_keep": kept_logits}
                if past_key_values is not None:
                    model_kwargs["past_key_values"] = past_key_values
                output = model(**model_kwargs)
            finally:
                for module, attribute, original in restore_functions:
                    setattr(module, attribute, original)
            torch.cuda.synchronize()
            prefill_seconds = time.monotonic() - t0
            for hook in hooks:
                hook.remove()
            if args.trace:
                if not full_stages.issubset(trace):
                    raise ValueError(f"Requested full trace stages were not captured: {sorted(full_stages.difference(trace))}")
                trace["text.logits"] = output.logits[0].float().cpu().numpy()
                source_dtypes["text.logits"] = str(output.logits.dtype)
                source_dtypes["text.embedding"] = str(model.model.embed_tokens.weight.dtype)
                for stage, values in trace.items():
                    np.asarray(values, dtype="<f4").tofile(destination / f"{stage}.f32")
                (destination / "trace.json").write_text(json.dumps({
                    key: {"rows": value.shape[0], "width": value.shape[1],
                          "sha256": sha256(destination / f"{key}.f32")}
                    for key, value in trace.items()}, indent=2) + "\n")
                (destination / "report.json").write_text(json.dumps({
                    "status": "captured", "input_ids": input_ids,
                    **({"prompt_input_ids": prompt_input_ids,
                        "decode_prefix_ids": decode_prefix_ids,
                        "captured_position": len(prompt_input_ids) + len(decode_prefix_ids) - 1,
                        "start_position": len(prompt_input_ids) + len(decode_prefix_ids) - 1,
                        "generated_index_to_predict": len(decode_prefix_ids),
                        "warm_seconds": warm_seconds,
                        "forward_mode": "forced-prefix cached one-query"}
                       if decode_prefix_ids is not None else {}),
                    "detail_query_rows": selected_rows,
                    "full_detail_stages": sorted(full_stages),
                    "stages": [{"name": key, "file": key + ".f32", "rows": value.shape[0],
                                "width": value.shape[1], "dtype": "F32",
                                "source_dtype": source_dtypes[key]}
                               for key, value in trace.items()],
                    "logits_rows": output.logits.shape[1], "logits_width": config.vocab_size,
                }, indent=2) + "\n")
            generated = []
            eos = config.eos_token_id
            stop_ids = [eos] if isinstance(eos, int) else eos
            limit = args.max_new_tokens if args.max_new_tokens is not None else case.get("max_new_tokens", 256)
            if limit < 0:
                raise ValueError("Generation limit must be nonnegative")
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
            "stop_reason": "not_generated" if not generated else "eos" if generated[-1] in stop_ids else "length",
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
