# Third-party notices

This extension uses the Apache-2.0 license. Model weights remain separately
distributed by Tencent under Apache-2.0; this repository contains no weights.

The safetensors loader, session adapter, tokenizer bridge and runner contracts
are adapted from mecattaf/granite-gufo-extension (Apache-2.0). Their original
implementation was developed against Gufo 0.39.0. Changes here remove image and
MTP state and implement Tencent HYV3 text and MoE semantics.

The Rust tokenizer bridge links Hugging Face tokenizers 0.23.1 (Apache-2.0)
and MiniJinja 2.12.0 (Apache-2.0); Cargo.lock pins all transitive sources.
No Python or Transformers runtime is linked into the extension.

Gufo is distributed separately under its own MIT license. HIP and hipBLASLt
are supplied by the host ROCm installation. Source provenance and arithmetic
contracts are documented in docs/MODEL-CONTRACTS.md.

RMS normalization reduction code incorporates PyTorch BSD-3-Clause material.
The full notice is retained in third_party/pytorch-LICENSE and installed with
the extension.
