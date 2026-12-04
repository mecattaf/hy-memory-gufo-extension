#!/usr/bin/env python3
"""Exercise the installed module through Gufo's real HTTP/cache host.

Run on compute inside runtime-test with the GPU allowed. This reuses the pinned
Gufo server lifecycle and SSE/metrics harness, starts only its own loopback
server, and writes a new evidence directory. The checks establish serving contracts. Independent model fidelity and semantic
quality are separate gates; these timings are not performance comparisons.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import re
import socket
import time
import threading
import urllib.error
import urllib.request
from pathlib import Path

GUFO_REVISION = "ca42c1761cc900cd823961e58d9c02ee9bf86133"
GUFO_HARNESS_FILES = {
    "tools/gufo/serving_bench.py": "afcb069b36fe7e55d06e6496db959c8d7618097389a728b0ef2501c6584cb6f4",
    "tools/gufo/model_bench/servers.py": "29f08c51bd4d5324aed59efe86a6f2c267285d9fc61c61c6214b6f2d0890ee22",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo-checkout", type=Path, required=True)
    parser.add_argument("--gufo-bin", type=Path, required=True)
    parser.add_argument("--extensions-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", default="hy-memory-30b-a3b")
    parser.add_argument("--manifest", type=Path, help="Optional public text cases, each with a messages array")
    parser.add_argument("--generation-reference", type=Path,
                        help="Frozen five-case independent generation fixture")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--port", type=int, default=8747)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.out.exists() or args.max_tokens < 32 or args.sessions < 2 or
            args.context < 2048 or not 1024 <= args.port <= 65535 or args.port == 8731):
        raise SystemExit("require new output, >=32 tokens, >=2 sessions, >=2048 context and a private port")
    with socket.socket() as available:
        available.bind(("127.0.0.1", args.port))
    # Compute receives a source-only staged checkout, without NAS Git metadata.
    # Verify the exact imported release files rather than trusting its path.
    for relative, expected in GUFO_HARNESS_FILES.items():
        if hashlib.sha256((args.gufo_checkout / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"requires unchanged Gufo {GUFO_REVISION}: {relative}")
    sys.path.insert(0, str(args.gufo_checkout / "tools"))
    from gufo.model_bench.servers import Server
    from gufo.serving_bench import benchmark_sampling, run_request

    cases = (json.loads(args.manifest.read_text()) if args.manifest else [
        {"id": "alice", "messages": [{"role": "user", "content":
            "Extract only stable personal facts as a JSON array of strings. "
            "Alice moved to Paris in 2021. Alice works at the Louvre. "
            "Do not infer facts that are not stated."}]},
        {"id": "bruno", "messages": [{"role": "user", "content":
            "Extract only stable personal facts as a JSON array of strings. "
            "Bruno lives in Lisbon. Bruno is a botanist. "
            "Do not infer facts that are not stated."}]},
    ])
    if len(cases) < 2:
        raise SystemExit("require two independent text cases")
    messages = [case["messages"] for case in cases[:2]]
    hashes = [hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
              for value in messages]
    if hashes[0] == hashes[1]:
        raise SystemExit("request isolation requires different inputs")
    generation_reference = None
    if args.generation_reference:
        generation_reference = json.loads(args.generation_reference.read_text())
        if len(generation_reference.get("cases", [])) != 5:
            raise SystemExit("generation reference must contain all five frozen cases")
    args.out.mkdir(parents=True)
    report = {"schema": "hymemory.serving-qualification.v1", "status": "running",
              "gufo_revision": GUFO_REVISION, "harness_files_sha256": GUFO_HARNESS_FILES,
              "model": args.model, "precision": "original BF16 weights; FP32 routing",
              "max_tokens": args.max_tokens, "sessions": args.sessions,
              "input_sha256": hashes, "requests": {}, "checks": {},
              "scope": "real HTTP/cache/cancellation behavior; independent model quality and speed comparisons separate",
              "context": args.context, "advertised_execution_plan": "serial",
              "model_revision": "64a460a94d5498b7316fb02395c72d01c47a7347",
              "gufo_binary_sha256": hashlib.sha256(args.gufo_bin.read_bytes()).hexdigest()}
    if generation_reference is not None:
        report["generation_reference"] = {
            "fixture_sha256": hashlib.sha256(args.generation_reference.read_bytes()).hexdigest(),
            "claim": "exact HTTP content and stop; token IDs and EOS identity require the runner batch",
            "cases": {},
        }
    report_lock = threading.RLock()

    def save():
        with report_lock:
            temporary = args.out / "report.tmp"
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(args.out / "report.json")

    def require(value, label):
        report["checks"][label] = bool(value)
        save()
        if not value:
            raise AssertionError(label)

    def create_server(label, ram):
        server = Server([], "/health", args.out / f"{label}.log",
                        env={"GUFO_EXTENSIONS_DIR": str(args.extensions_dir)})
        server.port = args.port
        server.command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
                          "--served-model-name", args.model, "--host", "127.0.0.1",
                          "--port", str(server.port), "--sessions", str(args.sessions),
                          "--context", str(args.context), "--temperature", "0", "--top-k", "0",
                          "--top-p", "1", "--repeat-penalty", "1", "--max-tokens", str(args.max_tokens),
                          "--cache-ram-bytes", ram, "--cache-disk", str(args.out / "disk"),
                          "--cache-disk-bytes", str(2 << 30), "--speculative", "off", "--log-level", "info"]
        return server

    def request(server, label, content, *, cache=True, temperature=0, extra=None, gate=None):
        observation = run_request(
            base_url=server.base_url, model=args.model, prompt="", messages=content,
            max_tokens=args.max_tokens, temperature=temperature, timeout_seconds=args.timeout,
            client_id=f"hymemory-serving-{label}", concurrency=min(args.sessions, 4) if gate else 1,
            repetition=0, request_index=0, case_id=label, start_gate=gate,
            cache_prompt=cache, extra_body=extra)
        with report_lock:
            report["requests"][label] = observation.public()
            save()
        return observation

    def post(server, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(server.base_url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error

    save()
    try:
        with create_server("ram", str(1 << 30)) as server:
            with urllib.request.urlopen(server.base_url + "/v1/models", timeout=10) as response:
                discovery = json.load(response)
            require(any(row["id"] == args.model for row in discovery["data"]), "model_discovery")
            cold = request(server, "cold", messages[0])
            require(cold.prompt_tokens > 0 and cold.completion_tokens > 0 and not cold.cache_hit,
                    "cold_request_executed")
            warm = request(server, "unchanged", messages[0])
            require(warm.completion_sha256 == cold.completion_sha256, "unchanged_retry_exact")
            require(warm.cached_prompt_tokens == warm.prompt_tokens and warm.prefill_tokens == 0,
                    "unchanged_retry_reuses_whole_prompt")
            explicit_none = request(server, "explicit-no-reasoning", messages[0],
                                    extra={"reasoning_effort": "none"})
            require(explicit_none.completion_sha256 == cold.completion_sha256,
                    "explicit_no_reasoning_matches_default")
            fresh = request(server, "cache-bypass", messages[0], cache=False)
            require(fresh.completion_sha256 == cold.completion_sha256 and
                    fresh.cached_prompt_tokens == 0 and fresh.prefill_tokens == fresh.prompt_tokens,
                    "explicit_cache_bypass_recomputes_exactly")
            plain_response = post(server, {"model": args.model, "messages": messages[0],
                "stream": False, "max_tokens": args.max_tokens, "cache_prompt": True,
                **benchmark_sampling(0, "gufo")})
            plain_choice = plain_response["choices"][0]
            plain_message = plain_choice["message"]
            plain_text = plain_message["content"]
            if plain_message.get("reasoning_content"):
                plain_text = "reasoning:" + plain_message["reasoning_content"] + "\ncontent:" + plain_text
            plain_hash = hashlib.sha256(plain_text.encode()).hexdigest()
            report["requests"]["greedy-nonstream"] = {
                "completion_sha256": plain_hash, "finish_reason": plain_choice["finish_reason"],
                "usage": plain_response["usage"]}
            require(plain_hash == cold.completion_sha256, "greedy_stream_nonstream_exact")
            other = request(server, "other-input", messages[1])
            require(other.cached_prompt_tokens == 0 and other.prefill_tokens == other.prompt_tokens,
                    "different_input_not_reused")
            peer_count = min(args.sessions, 4)
            gate = threading.Barrier(peer_count + 1)
            with concurrent.futures.ThreadPoolExecutor(max_workers=peer_count) as pool:
                peers = [pool.submit(request, server, f"peer-{i}", messages[i % 2], gate=gate)
                         for i in range(peer_count)]
                gate.wait()
                outputs = [future.result() for future in peers]
            require(all(output.completion_sha256 ==
                        (cold if i % 2 == 0 else other).completion_sha256
                        for i, output in enumerate(outputs)),
                    "interleaved_requests_isolated")
            require(all(output.physical_execution_width == 1 for output in outputs),
                    "advertised_serial_execution_width")

            unsupported = {"model": args.model, "messages": messages[0],
                           "max_tokens": 1,
                           "tools": [{"type": "function", "function": {"name": "echo",
                               "description": "Echo input", "parameters": {
                                   "type": "object", "properties": {"value": {"type": "string"}},
                                   "required": ["value"], "additionalProperties": False}}}]}
            rejected_status = None
            try:
                post(server, unsupported)
            except RuntimeError as error:
                matched = re.match(r"HTTP (\d+):", str(error))
                rejected_status = int(matched[1]) if matched else None
            report["unsupported_tools_http_status"] = rejected_status
            require(rejected_status is not None and 400 <= rejected_status < 500,
                    "unsupported_tools_rejected")
            recovered = request(server, "after-invalid-input", messages[0])
            require(recovered.completion_sha256 == cold.completion_sha256,
                    "recovery_after_invalid_input_exact")

            if generation_reference is not None:
                for case in generation_reference["cases"]:
                    budget = max(256, case["max_new_tokens"])
                    response = post(server, {
                        "model": args.model, "messages": case["messages"],
                        "stream": False, "cache_prompt": False,
                        "max_tokens": budget, "reasoning_effort": "none",
                        **benchmark_sampling(0, "gufo"),
                    })
                    choice = response["choices"][0]
                    content = choice["message"]["content"]
                    usage = response["usage"]
                    report["generation_reference"]["cases"][case["name"]] = {
                        "expected_prompt_tokens": len(case["input_ids"]),
                        "expected_generated_tokens_including_eos": len(case["generated_ids"]),
                        "http_prompt_tokens": usage.get("prompt_tokens"),
                        "http_completion_tokens": usage.get("completion_tokens"),
                        "requested_max_tokens": budget,
                        "finish_reason": choice["finish_reason"],
                        "expected_text_sha256": hashlib.sha256(case["output_text"].encode()).hexdigest(),
                        "actual_text_sha256": hashlib.sha256(content.encode()).hexdigest(),
                        "output_text": content,
                    }
                    require(content == case["output_text"],
                            f"reference_{case['name']}_content_exact")
                    require(choice["finish_reason"] == "stop",
                            f"reference_{case['name']}_stopped")

            # Exercise the host's schema support and deterministic sampled replay.
            grammar_messages = [{"role": "user", "content": "Return JSON with answer equal to 7."}]
            controls = {"seed": 1234, "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": {"type": "object",
                "properties": {"answer": {"type": "integer", "enum": [7]}},
                "required": ["answer"], "additionalProperties": False}}}}
            body = {"model": args.model, "messages": grammar_messages, "stream": False,
                    "max_tokens": args.max_tokens, "cache_prompt": True,
                    **benchmark_sampling(0.7, "gufo"), **controls}
            structured_message = post(server, body)["choices"][0]["message"]
            structured = structured_message["content"]
            require(json.loads(structured) == {"answer": 7}, "sampled_json_schema")
            sample = request(server, "sampled-stream", grammar_messages,
                             temperature=0.7, extra=controls)
            replay = request(server, "sampled-replay", grammar_messages,
                             temperature=0.7, extra=controls)
            full_text = structured
            if structured_message.get("reasoning_content"):
                full_text = "reasoning:" + structured_message["reasoning_content"] + "\ncontent:" + structured
            expected = hashlib.sha256(full_text.encode()).hexdigest()
            require(sample.completion_sha256 == replay.completion_sha256 == expected,
                    "stream_nonstream_seeded_replay_exact")
            # Close an executing stream, then require Gufo's request-correlated
            # terminal log to confirm cancellation reached generation. A closed
            # client socket alone is insufficient evidence.
            records = "\n".join(f"Person {i} lives in City {i} and likes plant {i}."
                                  for i in range(64))
            cancel_messages = [{"role": "user", "content":
                "Extract all personal facts from every numbered record. Return "
                "a JSON array containing a separate fact for each place and "
                "each plant. Do not abbreviate or omit any record.\n" + records}]
            cancel_body = {"model": args.model, "messages": cancel_messages, "stream": True,
                           "max_tokens": 1024, "cache_prompt": True,
                           **benchmark_sampling(0, "gufo")}
            req = urllib.request.Request(server.base_url + "/v1/chat/completions",
                    data=json.dumps(cancel_body).encode(), headers={"Content-Type": "application/json"})
            received, request_id, fragments = False, None, 0
            with urllib.request.urlopen(req, timeout=args.timeout) as response:
                request_id = response.headers.get("X-Request-ID")
                for line in response:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    choices = event.get("choices", [])
                    if any(choice.get("finish_reason") is not None for choice in choices):
                        raise AssertionError("cancellation case finished before interruption")
                    if any(choice.get("delta", {}).get("content") for choice in choices):
                        fragments += 1
                        if fragments >= 2:
                            received = True
                            break
            require(received and request_id is not None, "stream_interrupted_after_executing_output")
            deadline = time.monotonic() + 30
            terminal = None
            pattern = re.compile(rf"\brequest={re.escape(request_id)}\b.*\bfinish=cancelled\b")
            while time.monotonic() < deadline:
                terminal = next((line for line in server.log_path.read_text().splitlines()
                                 if pattern.search(line)), None)
                if terminal:
                    break
                time.sleep(0.05)
            require(terminal is not None, "server_observed_execution_cancellation")
            generated = re.search(r"\bgenerated_tokens=(\d+)", terminal)
            require(generated is not None and 0 < int(generated[1]) < 1024,
                    "cancelled_request_stopped_before_limit")
            report["cancellation"] = {"request_id": request_id, "terminal_log": terminal,
                                      "received_content_events": fragments}
            after = request(server, "after-cancel", messages[0])
            require(after.completion_sha256 == cold.completion_sha256, "retry_after_cancel_exact")
            # Exercise Gufo's documented six-turn session boundary check.
            # Semantic recall is recorded, not assumed from deterministic replay.
            turns = [
                "Remember the codeword maple and the number 17. Reply OK.",
                "Explain that remembered fact in detail.",
                "Which codeword and number did I ask you to remember?",
                "Update the remembered fact to codeword cedar and number 29. Reply OK.",
                "Recall the updated codeword and number.",
                "Return JSON with answer equal to 7.",
            ]
            report["conversation"] = {}
            for temperature in (0.0, 0.6):
                histories = []
                for repetition in range(2):
                    history, observations = [], []
                    for index, turn in enumerate(turns):
                        history.append({"role": "user", "content": turn})
                        payload = {"model": args.model, "messages": history,
                                   "stream": False, "cache_prompt": True,
                                   "max_tokens": 1 if index == 1 else args.max_tokens,
                                   "seed": 7, **benchmark_sampling(temperature, "gufo")}
                        if index == 5:
                            payload["response_format"] = controls["response_format"]
                        response = post(server, payload)
                        choice = response["choices"][0]
                        text = choice["message"]["content"]
                        observations.append({
                            "completion_sha256": hashlib.sha256(text.encode()).hexdigest(),
                            "finish_reason": choice["finish_reason"],
                            "usage": response["usage"],
                        })
                        history.append({"role": "assistant", "content": text})
                    histories.append(observations)
                label = "greedy" if temperature == 0 else "sampled"
                report["conversation"][label] = histories
                require([x["completion_sha256"] for x in histories[0]] ==
                        [x["completion_sha256"] for x in histories[1]],
                        f"six_turn_{label}_seeded_replay")
                require(histories[0][1]["finish_reason"] == "length" and
                        histories[0][-1]["finish_reason"] == "stop",
                        f"six_turn_{label}_mixed_stop_boundaries")
        with create_server("disk-restart", "off") as server:
            restored = request(server, "disk-restored", messages[0])
            require(restored.completion_sha256 == cold.completion_sha256,
                    "restart_disk_restore_exact")
            require(restored.cached_prompt_tokens == restored.prompt_tokens and restored.prefill_tokens == 0,
                    "restart_reuses_disk_whole_prompt")
        report["status"] = "pass"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    save()
    print(json.dumps(report["checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
