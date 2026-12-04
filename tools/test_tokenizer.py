#!/usr/bin/env python3
"""CPU conformance of the native C ABI against separately captured fixtures."""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path


class Bytes(C.Structure):
    _fields_ = [("data", C.c_void_p), ("len", C.c_size_t), ("capacity", C.c_size_t)]


class Ids(C.Structure):
    _fields_ = [("data", C.POINTER(C.c_int32)), ("len", C.c_size_t), ("capacity", C.c_size_t)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, action="append", required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    lib = C.CDLL(str(args.library.resolve()))
    handle = C.c_void_p
    bptr = C.POINTER(Bytes)
    lib.hymemory_tokenizer_open.argtypes = [C.c_char_p, C.c_size_t, bptr]
    lib.hymemory_tokenizer_open.restype = handle
    lib.hymemory_tokenizer_close.argtypes = [handle]
    lib.hymemory_bytes_free.argtypes = [Bytes]
    lib.hymemory_ids_free.argtypes = [Ids]
    lib.hymemory_tokenizer_encode.argtypes = [handle, C.c_char_p, C.c_size_t, C.c_int, C.POINTER(Ids), bptr]
    lib.hymemory_tokenizer_decode.argtypes = [handle, C.POINTER(C.c_int32), C.c_size_t, C.c_int, bptr, bptr]
    lib.hymemory_tokenizer_piece.argtypes = [handle, C.c_uint32, bptr, bptr]
    lib.hymemory_tokenizer_render.argtypes = [handle, C.c_char_p, C.c_size_t, bptr, bptr]
    lib.hymemory_tokenizer_token_id.argtypes = [handle, C.c_char_p, C.c_size_t]
    lib.hymemory_tokenizer_token_id.restype = C.c_int32
    lib.hymemory_tokenizer_is_stop.argtypes = [handle, C.c_int32]
    def take(value):
        result = C.string_at(value.data, value.len)
        lib.hymemory_bytes_free(value)
        return result
    def check(code, error):
        message = take(error).decode()
        if code:
            raise RuntimeError(message)
    error = Bytes()
    path = str(args.model_dir).encode()
    tokenizer = lib.hymemory_tokenizer_open(path, len(path), C.byref(error))
    check(0 if tokenizer else -1, error)
    def encode(text, special):
        raw = text.encode()
        result, error = Ids(), Bytes()
        check(lib.hymemory_tokenizer_encode(tokenizer, raw, len(raw), special, C.byref(result), C.byref(error)), error)
        ids = list(result.data[:result.len])
        lib.hymemory_ids_free(result)
        return ids
    def decode(ids, skip):
        buffer = (C.c_int32 * len(ids))(*ids)
        result, error = Bytes(), Bytes()
        check(lib.hymemory_tokenizer_decode(tokenizer, buffer, len(ids), skip, C.byref(result), C.byref(error)), error)
        return take(result).decode()
    def piece(id):
        result, error = Bytes(), Bytes()
        check(lib.hymemory_tokenizer_piece(tokenizer, id, C.byref(result), C.byref(error)), error)
        return take(result)
    def render(context):
        raw = json.dumps(context, ensure_ascii=False).encode()
        result, error = Bytes(), Bytes()
        check(lib.hymemory_tokenizer_render(tokenizer, raw, len(raw), C.byref(result), C.byref(error)), error)
        return take(result).decode()
    summary = {"status": "passed", "model_dir": str(args.model_dir), "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(), "encode_cases": 0, "chat_cases": 0}
    try:
        for path in args.fixture:
            fixture = json.loads(path.read_text())
            for name, expected in fixture["inputs"].items():
                assert hashlib.sha256((args.model_dir / name).read_bytes()).hexdigest() == expected, f"fixture/model mismatch: {name}"
            for case in fixture["encode"]:
                ids = encode(case["text"], case["special"])
                assert ids == case["ids"], ("encode", case["text"], ids, case["ids"])
                assert decode(ids, False) == case["decoded"], ("decode", case["text"])
                assert decode(ids, True) == case["decoded_skip_special"], ("skip-special", case["text"])
                if case["decoded"] == case["text"]:
                    assert b"".join(piece(id) for id in ids) == case["text"].encode(), "constraint piece bytes mismatch"
                summary["encode_cases"] += 1
            for case in fixture["chat"]:
                actual = render(case["context"])
                assert actual == case["rendered"], ("template", case["name"], repr(actual), repr(case["rendered"]))
                if "ids" in case:
                    assert encode(actual, False) == case["ids"], ("chat encode", case["name"])
                summary["chat_cases"] += 1
        eos = b"<eos:6124c78e>"
        id = lib.hymemory_tokenizer_token_id(tokenizer, eos, len(eos))
        assert id >= 0 and lib.hymemory_tokenizer_is_stop(tokenizer, id)
        assert decode([id], False) == eos.decode()
        assert decode([id], True) == ""
    finally:
        lib.hymemory_tokenizer_close(tokenizer)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
