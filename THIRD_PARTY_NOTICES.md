# Third-party notices

This extension uses the Apache-2.0 license. Model weights remain separately
distributed by Tencent under Apache-2.0; this repository contains no weights.

Model license check: at the pinned revision
`64a460a94d5498b7316fb02395c72d01c47a7347`,
`tencent/Hy-Memory-30B-A3B/LICENSE` (9,676 bytes, SHA-256
`a3927ec9759fe47b8b1895ce05b2fa2ee5ec09efd8edbc02267957789241583c`, pinned in
`models.lock.json` and installed with the weights) begins "Hy-Memory-30B-A3B
is licensed under Apache-2.0. Hy-Memory-30B-A3B does not impose any additional
restrictions beyond those specified in the license.", followed by the Apache
License 2.0 text, and the model card front matter declares
`license: apache-2.0`. It is not a Tencent community license, so
`extension.json` lists `apache-2.0`. Checked 2026-12-09.

The safetensors loader, session adapter, tokenizer bridge and runner contracts
are adapted from mecattaf/granite-gufo-extension (Apache-2.0). Their original
implementation was developed against Gufo 0.39.0. Changes here remove image and
MTP state and implement Tencent HYV3 text and MoE semantics.

The Rust tokenizer bridge links Hugging Face tokenizers 0.23.1 (Apache-2.0)
and MiniJinja 2.12.0 (Apache-2.0); Cargo.lock pins all transitive sources.
No Python or Transformers runtime is linked into the extension.
The complete transitive crate versions, original archive checksums, source
URLs and declared licenses are recorded in `docs/RUST-DEPENDENCIES.json`.
Configure and build never download: Cargo runs with `--frozen`. Before an
ordinary install, the README's explicit `cargo fetch --locked` step downloads
exactly the checksum-pinned crates.io archives in Cargo.lock. Configure
reads `Cargo.lock` and checks that every locked crate archive is present in
`CARGO_HOME`, which reads files only and launches no process. The module build then compiles those crates
and runs their build scripts and proc-macros locally, offline. The Nix build
uses its vendored source replacement with networking disabled. No crate
downloads occur during inference.

Gufo is distributed separately under its own MIT license. HIP, hipBLAS and
hipBLASLt are supplied by the host ROCm installation and found by the Gufo
SDK's HIP build; extension.cmake stops at configure if hip::host, roc::hipblas
or roc::hipblaslt is missing. Source provenance and arithmetic contracts are
documented in docs/MODEL-CONTRACTS.md.

RMS normalization reduction code incorporates PyTorch BSD-3-Clause material.
The full notice is retained in third_party/pytorch-LICENSE and installed with
the extension.

The full transitive Rust notices, including nested native Oniguruma sources,
are retained in `third_party/RUST-LICENSES.txt` and installed with the module.
The inventory links each original notice path and SHA-256 to its deduplicated
full-text section. Byte-identical license texts are shared without dropping
any crate/version/source attribution. For dual-licensed crates, the inventory
selects the Apache-2.0 option where available; mandatory MIT and Unicode-3.0
terms remain included. The Oniguruma C library has separate BSD-2-Clause terms.

The combined declared terms of this extension and its statically linked
Rust/native dependencies are `Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND
MIT AND Unicode-3.0`. The upstream crate license alternatives remain recorded
verbatim in the inventory; listing them does not select a GPL or LGPL option.
