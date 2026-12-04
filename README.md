# Hy-Memory for Gufo

Native Tencent [Hy-Memory-30B-A3B](https://huggingface.co/tencent/Hy-Memory-30B-A3B)
text generation on AMD Strix Halo (`gfx1151`), using the original BF16
safetensors checkpoint. No weight quantization or Python serving process.

Validation against Gufo 0.39.0, API 0.3.65 is recorded per source and installed
module in [QUALIFICATION.md](docs/QUALIFICATION.md): exact BF16 reference
comparisons and HTTP/cache checks. It uses the GPU; no NPU is required.
The [eight-case BF16/Q8 evaluation](docs/EVALUATION.md) records memory-writing
results separately from implementation fidelity.
The [registry submission](https://github.com/gufo-org/gufo-extension/pull/45)
is open for review; the extension has not yet been accepted into the catalog.

## Install and serve

Use the development environment matching the Gufo executable and its SDK.
The extension's Nix flake pins the tested release and all build dependencies:

```sh
nix build
./result/bin/gufo model install hy-memory-30b-a3b
./result/bin/gufo serve llm --model hy-memory-30b-a3b --context 16384
```

For an existing Gufo installation with a matching SDK:

```sh
gufo extension install . --yes
gufo model install hy-memory-30b-a3b
gufo serve llm --model hy-memory-30b-a3b --context 16384
```

At extension installation, native Cargo can download the readable Rust source
crates pinned by `Cargo.lock`; their published SHA-256 checksums are enforced
and the lockfile cannot change. A fresh Cargo cache therefore works without a
separate prefetch step. The Nix build keeps its pinned vendored sources and
offline Cargo configuration. This is build-time source preparation only;
inference does not fetch files or launch a Python process. The complete crate
version/checksum/source/license inventory is in
[RUST-DEPENDENCIES.json](docs/RUST-DEPENDENCIES.json).

Model installation downloads about 60.1 GB. All model files are pinned by
revision, size and SHA-256 in `models.lock.json`. Ordinary model weights retain
their original BF16 representation. Router gate weights are losslessly
upcast from BF16 to FP32 for routing; the released FP32 expert correction
bias stays FP32. Arithmetic details and reference compatibility adaptations are in
[MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md).

The default is greedy, non-reasoning memory writing. Supply extraction or
reconciliation prompts from your memory framework through the ordinary chat
API. This is a text model; there are no image, tool-calling or trained MTP
heads. The initial runner serializes model execution across independent
sessions and uses whole-prompt prefill. Context admission includes attention
scratch, so the model's positional limit is not a tested memory guarantee.

## Validation

[QUALIFICATION.md](docs/QUALIFICATION.md) records the required checks and
current evidence. Reference tests preserve the original tokenizer/template,
generated IDs including EOS, layer states, exact package versions and every
checkpoint-loading adaptation. Tests that skip missing weights do not count
as numerical passes. The separate writer evaluation makes no general quality
ranking or statistical speed-superiority claim.

The extension uses Gufo's scheduler, sampling, constraints, state accounting
and component cache interfaces. It supplies its own HYV3 model math and
checkpoint loading. No server, registry or cache service is added around Gufo.

Source is Apache-2.0; dependencies and adapted code are credited in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights remain
separately licensed and distributed by Tencent.
