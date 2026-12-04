#!/usr/bin/env python3
"""Capture the frozen SDK writer requests and raw HTTP bodies for private review.

This client sends each request once. It does not launch a server, retry, repair
answers, score them, or treat request wall time as a speed measurement.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request


CORPUS = Path(__file__).resolve().parents[1] / "tests/quality/sdk-v1"
EXTRA_BODY_KEYS = {"reasoning_effort", "reasoning", "chat_template_kwargs", "cache_prompt"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def write_private(path, data):
    with path.open("xb") as output:
        os.chmod(path, 0o600)
        output.write(data)


def write_json(path, value):
    write_private(path, json.dumps(value, ensure_ascii=False, indent=2,
                                  allow_nan=False).encode("utf-8") + b"\n")


def validate_endpoint(endpoint):
    parsed = urllib.parse.urlsplit(endpoint)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != "/v1/chat/completions" or parsed.port is None
            or parsed.port == 8731):
        raise ValueError("endpoint must be an explicit private loopback HTTP "
                         "/v1/chat/completions URL; production port8731 is refused")


def validate_extra_body(extra):
    if not isinstance(extra, dict) or set(extra) - EXTRA_BODY_KEYS:
        raise ValueError("extra body accepts only renderer/cache controls; cannot override "
                         "model, messages, sampling, penalties, logits or constraints")
    if "cache_prompt" in extra and type(extra["cache_prompt"]) is not bool:
        raise ValueError("cache_prompt must be a boolean")
    if "reasoning_effort" in extra and extra["reasoning_effort"] not in (None, "none", "no_think"):
        raise ValueError("reasoning_effort must explicitly disable thinking or be null")
    if "reasoning" in extra:
        reasoning = extra["reasoning"]
        if (not isinstance(reasoning, dict) or set(reasoning) != {"enabled"}
                or reasoning["enabled"] is not False):
            raise ValueError("reasoning control must be {\"enabled\":false}")
    if "chat_template_kwargs" in extra:
        kwargs = extra["chat_template_kwargs"]
        if not isinstance(kwargs, dict) or set(kwargs) - {"reasoning_effort", "enable_thinking"}:
            raise ValueError("chat_template_kwargs accepts only non-thinking renderer controls")
        if "reasoning_effort" in kwargs and kwargs["reasoning_effort"] != "no_think":
            raise ValueError("template reasoning_effort must disable thinking")
        if "enable_thinking" in kwargs and kwargs["enable_thinking"] is not False:
            raise ValueError("template enable_thinking must be false")
    canonical(extra)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code,
                                     "redirects are refused", headers, fp)


def load_frozen_corpus():
    raw = (CORPUS / "requests.json").read_bytes()
    manifest_raw = (CORPUS / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    expected = next(row for row in manifest["files"] if row["file"] == "requests.json")
    if len(raw) != expected["bytes"] or sha256(raw) != expected["sha256"]:
        raise ValueError("frozen requests.json bytes do not match manifest")
    requests = json.loads(raw)
    if len(requests) != 8 or manifest["cases"] != 8:
        raise ValueError("expected exactly eight frozen SDK writer requests")
    for request, entry in zip(requests, manifest["requests"], strict=True):
        if (request["name"] != entry["id"]
                or not re.fullmatch(r"[a-z0-9-]+", request["name"])
                or sha256(canonical(request["messages"])) != entry["canonical_messages_sha256"]
                or sha256(canonical(request)) != entry["canonical_request_sha256"]
                or request["max_new_tokens"] != 2000
                or request["temperature"] != 0 or request["top_p"] != 1
                or request["seed"] != 0 or request["reasoning_effort"] != "no_think"
                or request["reasoning"] != {"enabled": False}):
            raise ValueError("frozen request controls or canonical messages changed")
    return requests, manifest, raw, manifest_raw


def capture(args):
    validate_endpoint(args.endpoint)
    if not args.model or args.timeout <= 0:
        raise ValueError("model must be nonempty and timeout must be positive")
    extra = json.loads(args.extra_body)
    validate_extra_body(extra)
    provenance_raw = args.provenance.read_bytes()
    if not isinstance(json.loads(provenance_raw), dict):
        raise ValueError("supplied provenance must be a JSON object")
    requests, manifest, corpus_raw, manifest_raw = load_frozen_corpus()
    # mkdir is the admission guard: existing directories, files and symlinks fail.
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    write_private(args.out / "provenance.json", provenance_raw)
    write_private(args.out / "corpus-requests.json", corpus_raw)
    write_private(args.out / "corpus-manifest.json", manifest_raw)
    report = {
        "schema": "hymemory.private-quality-http-capture.v1",
        "endpoint": args.endpoint, "model": args.model,
        "corpus_sha256": sha256(corpus_raw),
        "corpus_manifest_sha256": sha256(manifest_raw),
        "frozen_payload_sha256": manifest["frozen_payload_sha256"],
        "supplied_provenance_sha256": sha256(provenance_raw),
        "client_sha256": sha256(Path(__file__).read_bytes()),
        "transport_mapping": {
            "max_new_tokens": "max_tokens",
            "logical_no_think": {
                "frozen_corpus_controls": {"reasoning_effort": "no_think", "reasoning": {"enabled": False}},
                "default_wire_fields": "omitted; native renderer support differs by runtime",
                "fulfilment": "Native server CLI documented in supplied provenance, or explicit --extra-body renderer controls",
                "renderer_verification": "Client records controls but does not independently verify rendered prompt IDs",
            },
        },
        "extra_body": extra, "attempts_per_request": 1,
        "timing_scope": "HTTP request wall time only; not a model speed claim",
        "status": "incomplete", "cases": [],
    }
    write_json(args.out / "capture-plan.json", report)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    failure = None
    for case, entry in zip(requests, manifest["requests"], strict=True):
        directory = args.out / case["name"]
        directory.mkdir(mode=0o700)
        body = {"model": args.model, "messages": case["messages"],
                "max_tokens": 2000, "temperature": 0, "top_p": 1, "seed": 0,
                "stream": False, **extra}
        request_raw = canonical(body)
        write_private(directory / "request.json", request_raw)
        result = {"name": case["name"],
                  "canonical_messages_sha256": entry["canonical_messages_sha256"],
                  "request_bytes": len(request_raw), "request_sha256": sha256(request_raw)}
        request = urllib.request.Request(args.endpoint, data=request_raw,
                                         headers={"Content-Type": "application/json"}, method="POST")
        started = time.monotonic()
        try:
            try:
                response = opener.open(request, timeout=args.timeout)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                response_raw = response.read()
                result["http_status"] = response.status
                result["response_headers"] = list(response.headers.items())
            result["wall_seconds"] = time.monotonic() - started
            write_private(directory / "response.body", response_raw)
            result.update(response_bytes=len(response_raw), response_sha256=sha256(response_raw))
            if result["http_status"] != 200:
                raise ValueError(f"HTTP status {result['http_status']}")
            parsed = json.loads(response_raw)
            choice = parsed["choices"][0]
            content = choice["message"]["content"]
            reasoning_content = choice["message"].get("reasoning_content")
            if not isinstance(content, str):
                raise ValueError("response message content must be a string")
            if reasoning_content is not None and not isinstance(reasoning_content, str):
                raise ValueError("response reasoning_content must be a string or null")
            result.update(usage=parsed.get("usage"), finish_reason=choice.get("finish_reason"),
                          content=content, content_sha256=sha256(content.encode("utf-8")),
                          reasoning_content=reasoning_content,
                          reasoning_content_sha256=(sha256(reasoning_content.encode("utf-8"))
                                                    if reasoning_content is not None else None))
        except Exception as error:
            result.setdefault("wall_seconds", time.monotonic() - started)
            result["error"] = f"{type(error).__name__}: {error}"
            failure = result["error"]
        write_json(directory / "receipt.json", result)
        report["cases"].append(result)
        if failure is not None:
            break
    report["status"] = "complete" if failure is None else "failed_without_retry"
    write_json(args.out / "capture.json", report)
    if failure is not None:
        raise RuntimeError(f"capture stopped after one attempt: {failure}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-body", default="{}",
                        help="Explicit non-thinking renderer/cache controls only; default wire uses common OpenAI fields")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    try:
        report = capture(args)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"capture_quality_http: {error}\n")
    print(json.dumps({"status": report["status"], "cases": len(report["cases"]),
                      "out": str(args.out)}))


if __name__ == "__main__":
    main()
