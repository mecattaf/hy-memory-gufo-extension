# Hy-Memory for Gufo

Native Tencent [Hy-Memory-30B-A3B](https://huggingface.co/tencent/Hy-Memory-30B-A3B)
text generation on AMD Strix Halo (`gfx1151`), using the original BF16
safetensors checkpoint. No weight quantization or Python serving process.

Validation against Gufo 0.39.0, API 0.3.65 is recorded per source and installed
module in [QUALIFICATION.md](docs/QUALIFICATION.md): exact BF16 reference
comparisons and HTTP/cache checks. It uses the GPU; no NPU is required.
Version 0.1.2 changes only build checks and cleanup logging; its measured
outputs are identical to 0.1.1's.
The [eight-case BF16/Q8 evaluation](docs/EVALUATION.md) records memory-writing
results separately from implementation fidelity.
The registry accepted 0.1.1 ([gufo-org/gufo-extension#45](https://github.com/gufo-org/gufo-extension/pull/45));
0.1.2 addresses that review's notes. Version 0.1.3 tightens the API range and
lists the build dependencies. It keeps the same model implementation.
Version 0.1.4 declares only the API floor (`>= 0.3.111`) so later Gufo
revisions accept it. It has no code change. Version 0.1.5 keeps that code and
adds [benchmarks](docs/BENCHMARKS.md) measured on Gufo 0.46.0 (API 0.3.154).
The extension includes Gufo experimental
headers, which Gufo may change; a later release fixes the build if so.

## Install and serve

Use the development environment matching the Gufo executable and its SDK.
The extension's Nix flake pins the SDK revision and all build dependencies:

```sh
nix build
./result/bin/gufo model install hy-memory-30b-a3b
./result/bin/gufo serve llm --model hy-memory-30b-a3b --context 16384
```

For an existing Gufo installation with a matching SDK, prepare the locked Rust
sources explicitly, then install:

```sh
# The pinned development shell supplies Cargo; this is the explicit fetch step.
nix develop --command cargo fetch --locked --manifest-path src/hymemory/tokenizer-rs/Cargo.toml
gufo extension install "$PWD" --yes
gufo diagnose --section extensions --json
gufo model install hy-memory-30b-a3b
gufo serve llm --model hy-memory-30b-a3b --context 16384
```

The fetch step is the only crate download: exactly the 95 checksum-pinned
crates.io archives in `Cargo.lock`, with no Git or path sources. Any Cargo
1.78 or newer can run it. It fills `CARGO_HOME` (default `~/.cargo`), which
the installer must also see. Configure and build use Cargo `--frozen`; they
never fetch missing sources. Configure first reads `Cargo.lock` and checks
that every locked crate is present in `CARGO_HOME` (files only, no process,
the same check as the granite extension), and stops with the fetch command if
anything is missing. A configured Cargo source replacement, such as Nix's
vendored sources, skips this check. To install by registry name or URL,
run the fetch step from a checkout of the same revision first. The `nix build`
path needs no fetch step: it vendors the same lockfile and builds offline.
This is build-time source preparation only; inference does not fetch files or
launch a Python process. The complete crate version/checksum/source/license
inventory is in [RUST-DEPENDENCIES.json](docs/RUST-DEPENDENCIES.json).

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

## Build requirements

- Cargo and rustc, Rust 1.88 or newer: the `rust-version` in
  `src/hymemory/tokenizer-rs/Cargo.toml`. Rust 1.88.0 is the qualified
  toolchain. Cargo 1.78 or newer reads the version 4 lockfile.
- ROCm HIP, hipBLAS and hipBLASLt, as the imported targets `hip::host`,
  `roc::hipblas` and `roc::hipblaslt` that the Gufo SDK's HIP build finds.

Configure checks that cargo, rustc and the three ROCm targets exist, and stops
with a message naming what is missing; Cargo enforces the Rust version when it
builds. The manifest lists the Nix packages for these dependencies. The
SDK must still provide the imported ROCm targets.

## Gufo compatibility

Version 0.1.5 pins the Gufo development build at `1669d55c`. Its manifest
declares extension API 0.3.111 or later; later 0.3 Gufo revisions accept it.
For Gufo 0.39.0 through 0.41.0 use
[v0.1.2](https://github.com/mecattaf/hy-memory-gufo-extension/tree/v0.1.2).
Rebuild the module for each Gufo version.
The following headers can change outside the public API guarantee.

| Header | Used for | Sources |
| --- | --- | --- |
| `<gufo/ext/experimental/weight_upload.hpp>` | `gufo::hip::WeightUpload` | `src/hymemory/text_internal.hpp`, `text.hip` |
| `<gufo/ext/experimental/state_memory.hpp>` | `gufo::mem::SessionState::Create`, the session-state allocation Gufo's `docs/extension-api.md` prescribes | `src/hymemory/session.hpp`, `session.cpp` |
| `<gufo/ext/experimental/admission_query.hpp>` | `gufo::hip::QueryAdmissionMemory` | `src/hymemory/runner.cpp` |

No promised equivalent exists in Gufo 0.39.0-0.41.0; 0.1.2 replaced
`experimental/hip_utils.hpp` with a local cleanup logger. No `families/`
header is included and `gufo::qwen_family` is not linked. `roc::hipblas` and
`roc::hipblaslt` are SDK-found imported targets outside the API table.

Known to build 0.1.2 ([QUALIFICATION.md](docs/QUALIFICATION.md)):

| Gufo | Commit | API | Rust | Evidence |
| --- | --- | --- | --- | --- |
| 0.39.0 | `ca42c1761cc900cd823961e58d9c02ee9bf86133` | 0.3.65 | 1.88.0 | Pinned release: Nix build, explicit fetch and network-less install, GPU tests, output identical to 0.1.1, 34/34 HTTP checks |
| 0.40.0 | `37f2000f4a46aea9a63e481c1fa26c7b014d4f21` | 0.3.67 | 1.88.0 | Nix `.#modules` build and provider check; not served |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | 1.100.1 | Nix `.#modules` build, provider check, 34/34 HTTP checks with output identical to 0.1.1 |

Check these headers when updating Gufo.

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
separately distributed by Tencent under Apache-2.0, verified against the
LICENSE at the pinned revision (see THIRD_PARTY_NOTICES.md).
