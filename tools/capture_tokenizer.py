#!/usr/bin/env python3
"""Capture independent Hugging Face tokenizer/Jinja conformance fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    texts = [
        "", "Hello!", " Alice moved to Paris in 2021.",
        "数字123456789 中文、日本語。", "العربية עברית हिन्दी",
        "é e\u0301 🦉👩🏽‍💻", "\t  a\r\nb\n\n", "\x00\x01\x7f",
        "<eos:6124c78e><think></think>",
        "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>",
        '{"memories": ["prefers concise answers", "vegetarian"]}',
    ]
    encode = []
    for text in texts:
        for special in (False, True):
            ids = tokenizer.encode(text, add_special_tokens=special)
            encode.append({"text": text, "special": special, "ids": ids,
                           "decoded": tokenizer.decode(ids, skip_special_tokens=False),
                           "decoded_skip_special": tokenizer.decode(ids, skip_special_tokens=True)})
    contexts = []
    basic = [{"role": "user", "content": "Extract facts: Alice lives in Paris."}]
    for effort in (None, "no_think", "low", "high", "invalid"):
        context = {"messages": basic, "add_generation_prompt": True}
        if effort is not None:
            context["reasoning_effort"] = effort
        contexts.append(("effort-" + str(effort), context))
    contexts.extend([
        ("system-concat", {"messages": [
            {"role": "system", "content": "Extract explicit facts."},
            {"role": "system", "content": "Do not infer."}, *basic],
            "add_generation_prompt": True}),
        ("multiturn", {"messages": [*basic,
            {"role": "assistant", "content": '{"memories":["Alice lives in Paris."]}',
             "reasoning_content": "Private historical reasoning."},
            {"role": "user", "content": "Alice now lives in Lyon."}],
            "add_generation_prompt": True}),
        ("assistant-last", {"messages": [*basic,
            {"role": "assistant", "content": "Partial answer"}],
            "add_generation_prompt": True}),
        ("no-generation", {"messages": basic, "add_generation_prompt": False}),
        ("text-parts", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "Alice "}, "moved ",
            {"type": "text", "text": "to Paris."}]}], "add_generation_prompt": True}),
        ("null-content", {"messages": [{"role": "user", "content": None}],
            "add_generation_prompt": True}),
    ])
    chat = []
    for name, context in contexts:
        kwargs = {key: value for key, value in context.items() if key != "messages"}
        rendered = tokenizer.apply_chat_template(context["messages"], tokenize=False, **kwargs)
        ids = tokenizer.apply_chat_template(context["messages"], tokenize=True, **kwargs)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        assert ids == tokenizer.encode(rendered, add_special_tokens=False)
        assert ids.count(120000) == 1, "BOS must occur exactly once"
        chat.append({"name": name, "context": context, "rendered": rendered, "ids": ids})
    result = {
        "reference": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                      "model": "tencent/Hy-Memory-30B-A3B",
                      "revision": "64a460a94d5498b7316fb02395c72d01c47a7347"},
        "inputs": {name: hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest()
                   for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json")},
        "encode": encode, "chat": chat,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"out": str(args.out), "encode": len(encode), "chat": len(chat)}))


if __name__ == "__main__":
    main()
