# Qualification

Target: Gufo v0.39.0, commit
`ca42c1761cc900cd823961e58d9c02ee9bf86133`, extension API 0.3.65,
on Linux x86-64 AMD Strix Halo (`gfx1151`). The model revision is
`64a460a94d5498b7316fb02395c72d01c47a7347`.

Results below identify the source and artifact actually tested. Numerical
fidelity, serving behavior and semantic memory quality are separate checks;
no superiority claim is made.

## Release 0.1.2 (2026-12-09)

Tested source: commit `ee41e9269991b8c0d68a93f1c3c551538854786c`, 83 tracked
files, Gufo source digest
`sha256:2a76790ee6d8ee644597a3ef324f5c5976347f102ff15ee9d9f6799ce1765f10`.
The commit that adds this section changes only `README.md`,
`THIRD_PARTY_NOTICES.md` and this file, so the release revision has a
different tree digest; the registry entry names that digest.

Changes from 0.1.1 (`510621531346d37436ec277a2c2625134802a1cb`): Cargo
`--frozen` behind an explicit `cargo fetch --locked` step and a file-only
configure check of the fetched crates; configure checks for cargo, rustc,
`hip::host`, `roc::hipblas` and `roc::hipblaslt`; and a local
`LogCleanupError` in `native_ops.hip` and `tools/pv_probe.cpp` in place of
`experimental/hip_utils.hpp`. No model math changed: `text.hip`, `runner.cpp`,
`native_ops.hpp`, the tests, the probes other than `pv_probe.cpp`, and the
comparison and serving tools are byte-identical to 0.1.1.

Host: Gufo 0.39.0 from `flake.lock` (`ca42c1761cc900cd823961e58d9c02ee9bf86133`,
API 0.3.65), Rust 1.88.0 (`rust-minimal-1.88.0`, found through the SDK's
`profile.cmake`), AMD Strix Halo `gfx1151`. Both local model snapshots match
all 57 files of `models.lock.json` by size and SHA-256 at revision
`64a460a94d5498b7316fb02395c72d01c47a7347`.

### Build and installation

| Check | Result |
| --- | --- |
| `nix build .#modules`, `nix build` | Pass. The tokenizer builds with Cargo `--frozen` from the vendored lockfile. Modules `/nix/store/kf15gzvq9j36zzx43r8i3vdqhgn68n2z-gufo-hymemory-modules-0.1.2`, module SHA-256 `555e1676ec55a92162c9352d068512a58601e7ab0035d6675b3d393fbff032b7`. `gufo diagnose` reports `hy-memory-30b-a3b` available. |
| Explicit fetch, then network-less path install | Pass, twice: with the SDK's Cargo 1.88.0, and as the README's literal `nix develop --command cargo fetch --locked ...`. Each fetch into an empty `CARGO_HOME` stored 95 crate archives and no Git checkouts. `gufo extension install` under `unshare -rn` then installed 0.1.2 with the digest above, the installed source equal to the 83 tracked files, and the provider available. Module SHA-256 `1e47157657f16bae9c2b427f781b0331df8423f4061730af42d57eef3e67fc6a` and `274e407dc10f203f7c890817b9b0655adb3fedaedc0efa5b6fc2791ba0b059c9`. |
| Install from the public Git revision | Pass: `gufo extension install https://github.com/mecattaf/hy-memory-gufo-extension@ee41e9269991b8c0d68a93f1c3c551538854786c --yes` into a fresh extension directory, after the explicit fetch from a fresh clone of that revision. Networking stayed on for the Git fetch; Cargo ran `--frozen` and the 95 crate archives were unchanged afterwards. `installed.json` records kind `git`, that revision and the digest above; the installed source equals the clone; the provider is available. Module SHA-256 `ee02dd67f4478da605f83dbae95c0796e68008514c8a95fba109b7119eb740ed`. |
| Empty `CARGO_HOME`, no network | Configure exits 1 at `tokenizer-rs/CMakeLists.txt:94`: "hymemory: 95 crates.io packages locked in Cargo.lock are not prepared in .../cargo/registry", a truncated crate list, and the fetch command with the SDK's cargo and rustc paths. Nothing compiled; `CARGO_HOME` stayed empty. |
| Missing cargo or rustc | With `-DHYMEMORY_CARGO=/nonexistent/cargo` or `-DHYMEMORY_RUSTC=/nonexistent/rustc`, configure exits 1: "hymemory builds its tokenizer from Rust sources and needs cargo and rustc (Rust 1.88 or newer)", naming the variable. Nothing compiled. |
| Missing ROCm target | The unmodified SDK already requires hip, hipBLAS and hipBLASLt, so this guard cannot fire there. With an SDK copy edited to drop `find_package(hipblaslt REQUIRED)`, configure stops at `extension.cmake:24`: "gufo_hymemory_hip links roc::hipblaslt, which this Gufo SDK did not provide". |
| Cargo source replacement | With `vendored-sources` configured the crate check is skipped and configure passes. |
| Cargo 1.100.1 fetch | The same 95 archives; `Cargo.lock` unchanged. |
| Static checks | No `execute_process`, `FetchContent`, `file(DOWNLOAD)`, `install(CODE)` or `ExternalProject`. No `getenv`, socket or process calls in shipped sources; the Rust bridge uses no environment, network or process API. |
| `clang-format` | `native_ops.hip` and `tools/pv_probe.cpp` are clean. Six older differences remain in `tools/runner_probe.cpp`, unchanged since 0.1.1. |

The module embeds its build path, so builds of the same source digest have
different module SHA-256 values. The served module of each run is named below.

### Tests and parity on gfx1151

The SDK sets `BUILD_TESTING` off ("Extension tests build with a Gufo
checkout"), so configuring the SDK with `-DBUILD_TESTING=ON` builds no test
target. The tests were built in-tree on the pinned Gufo 0.39.0 source in its
`checked` development environment, with `BUILD_TESTING=ON`;
`native_ops.hip` and `pv_probe.cpp` compiled without warnings. Every run used
`runtime-test`. Test binary SHA-256 prefixes: model contract `7a777125`,
tokenizer `adbabace`, session `4e65b247`, native operators `78a7a881`, launch
geometry `99b57dc1`, PV probe `6255b487`, runner probe `523297ee`, eval probe
`da9b9b06`.

| Check | Result |
| --- | --- |
| `ctest -L hymemory`, BF16 snapshot | 5/5 pass: 33 tokenizer/template cases; model contract with one original profile, 40 mutations rejected and eight loader checks; all 11 session/cache checks; native operators, including exact frozen Torch attention; launch geometry. Without a GPU, the three CPU tests also pass. |
| PV layout probe | Mismatch counts equal 0.1.1's: zero for both head-major variants and hipBLAS token-major, one BF16 word (`1.1920928955078125e-7`) for each hipBLASLt token-major variant. Output byte-identical to 0.1.1's. |
| Full 48-layer cached capture, 2,648-token speaker prompt | All 1,102 stages bit-exact against the original Torch teacher, including all 120,832 logits and all 47 router expert sets and weights. Byte-identical to 0.1.1's capture (1,103 files). |
| Complete greedy generation | Five frozen cases and the speaker case: all 396 IDs, including six EOS stops, match the teacher. Identical to 0.1.1's output in every field except timing, including log-probabilities. |
| HTTP `serving_check.py`, Gufo 0.39.0 | 34/34 with the network-less installed module (`1e471576...`) and with the Nix module (`555e1676...`), engine SHA-256 `b0bbec5f96aed3c0355e46dbe1349f30e8e354e2dcc44a623bd6b72a7ce2b272`. Check results, all 13 request completion hashes, token and cache counts, the five reference answers and both six-turn conversations equal the 0.1.1 report. |
| HTTP `serving_check.py`, Gufo 0.41.0 | 34/34 with the 0.41.0 module below, engine SHA-256 `1284049eb0fddec0a388d1d9aa5db189fd59944da08c79d02d20f3097e0ffc03`. Same equality with 0.1.1 as above. The report names `gufo_revision` `ca42c176` because the harness takes its client files from the pinned 0.39.0 checkout. |

No run logged a cleanup failure, a crash line or a coredump.

### Gufo compatibility builds

Built with `nix build .#modules --override-input gufo github:gufo-org/gufo/<commit>`:

| Gufo | Commit | API | Rust | Modules | Result |
| --- | --- | --- | --- | --- | --- |
| 0.40.0 | `37f2000f4a46aea9a63e481c1fa26c7b014d4f21` | 0.3.67 | 1.88.0 | `/nix/store/la6370ij27r914a2vvp0856ji8zhj8vk-gufo-hymemory-modules-0.1.2` | Builds with `--frozen`; provider available. Not served. |
| 0.41.0 | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | 0.3.76 | 1.100.1 | `/nix/store/gm88h5g0dcm2c3zlnl78bvp9qvg34gwy-gufo-hymemory-modules-0.1.2` | Builds with `--frozen`; provider available; 34/34 HTTP checks as above. |

### Not repeated for 0.1.2

0.1.1's cache-upgrade audit, the eight-case SDK HTTP comparison and the
performance sample were not rerun. An unrelated workload shared the GPU
during these runs, so their timings are not performance measurements.

## Cached-attention correction (0.1.1)

The [focused evidence record](artifacts/cached-attention-0.1.1.json) retains
the unchanged reference identity, failed controls and corrected source hashes.

A longer SDK memory prompt exposed a cached-decoding difference that the
five short reference cases did not exercise. The complete 2,648-token
prefill matched across all 48 layers, but the first cached query produced one
different BF16 value in the attention probability-times-value product.
Its maximum absolute difference was `1.1920928955078125e-7`; later layers and
generated tokens amplified it. Identical attention probabilities and full
key/value caches ruled out prompt processing and softmax as its cause.

A fixed-input probe isolated the multiplication layout. Matching only unused
leading dimensions did not fix the difference. Matching the pinned Torch
contiguous repeated-value layout did, without changing the original teacher,
weights or numerical tolerances. Version 0.1.1 applies that layout to
one-query attention and reserves its buffer within the declared memory claim.

The corrected full-model cached capture matches all 1,102 shared observed
stages and all 120,832 logits exactly on the same history. Complete generation
also matches all 396 emitted IDs across the five original cases and the longer
speaker case, including six actual EOS stops. The frozen operator fixture and
all 11 session/cache checks pass. These are bounded numerical results, not a
memory-quality score. Numerical profile
`hymemory-bf16-v2` excludes old frontiers while preserving the component byte
layout. Complete generation, immutable installation and cache-upgrade evidence
are recorded separately in the [0.1.1 release evidence](https://github.com/mecattaf/hy-memory-gufo-extension/releases/download/v0.1.1/qualification-v0.1.1.json).

## Earlier frozen implementation result (2026-12-04)

Source commit: `174b824ca2bef801e6e452e1fac7bc5d3f5062fa`.
The [compact evidence record](artifacts/qualification-174b824.json) names the
exact source archive, native probes, installed module and reference versions.
Its numerical checks use the unchanged Transformers eager arithmetic after
the documented checkpoint shape/key compatibility adaptation.

| Check | Result | Scope |
| --- | --- | --- |
| Full-model forward | Bit-for-bit exact across 51 stages and all 12,083,200 logits | 100 input tokens, all 48 layers; original BF16 checkpoint |
| Complete greedy generation | All 237 generated IDs, five actual EOS stops, input IDs, rendered prompts and decoded answers exact | Five frozen independent cases; output fidelity, not a memory-quality score |
| Long-context forward | Four full hidden states and last-token logits bit-for-bit exact | 16,384 tokens, first two layers; not a full-48-layer eager-reference claim at that length |
| Native operators and state | Frozen Torch fixture and all 11 session/cache checks pass | Fresh binaries from the frozen production source |
| Installed module HTTP | All 34 checks pass | Five reference answers, SSE, neutral/default reasoning, greedy/seeded replay, JSON schema, concurrent isolation, cancellation/retry, six-turn replay and disk restart |

The HTTP suite used context 4,096 and two independent sessions with serial
execution width one. The restarted server restored all 52 prompt tokens from
disk with zero prefill tokens and the exact answer. Cancellation was observed
after real output, then the retry matched. Complete native logs were retained;
both owned servers shut down on SIGTERM, with no crash lines or coredumps in
the measured UTC interval.

HTTP completion counts exclude EOS, while the native correctness probe
retains the actual terminal token: the five counts are respectively
67/46/55/35/29 and 68/47/56/36/30. Identical decoded text alone was never
accepted as strict token parity.

The installed module's 79 source files match the clean Git archive. Its SDK
profile and declared dependencies were checked independently without GPU
access. The immutable public-Git installation is a separate publication gate;
the recorded Nix path installation does not claim native Git revision metadata.

## Early bounded results (2026-12-04)

These checks used the initial source staged into the Gufo 0.39.0 development
build on Strix Halo. They predate the final frozen release; install and final
source qualification must be repeated on the artifact proposed for review.

| Check | Observed result | Scope |
| --- | --- | --- |
| Model metadata | Pass: one original config and 40 incompatible mutations rejected | Weight-free graph, type, token, routing, RoPE and precision-profile validation |
| Loader integration follow-up | Pass: eight checks using tiny real safetensors shards | BF16/FP32 payload/layout, inventory/missing tensors, duplicate names, traversal, payload bounds and native-upload descriptor/range agreement; no model/GPU required |
| Tokenizer | Pass: 22 encoding and 11 template cases plus native request negative controls | Pinned tokenizer/Jinja comparison; model numerical fidelity is separate |
| Native operator test | Pass: routing, weighted BF16 accumulation and eager causal GQA | Small real-GPU cases against independent CPU formulas; not a full-checkpoint parity result |
| Component cache | Pass: all 11 checks | Real GPU KV/frontier bytes, reversed transfer pieces, incomplete restore, failure latch/reset, repeated restore, slot state isolation, geometry/position rejection and mutation guards |

A fresh-cache installation through the real module installer also passes:
`CARGO_HOME` was asserted absent and then created empty, native Cargo
`--locked` fetched 84 source archives for the Linux build, the tokenizer
compiled, and Gufo reported the extension installed and ready. The 95-package
lockfile additionally includes other-target dependencies. The source digest,
module SHA-256, Cargo lock/CMake hashes and scope are retained with the report.
A separate negative control changes the local crate version without updating
`Cargo.lock`; native `cargo metadata --locked --offline` exits 101 and refuses
the lock update before compilation. All 95 original dependency archives also
match their lockfile SHA-256 values, and the complete notice inventory matches
its installed license bundle hash. Version 0.1.2 replaces this path: configure
and build use `--frozen`, and an empty cache stops at configure with the
README's fetch command.

This was a local-path dependency test, with no GPU devices exposed. The local
source copy included untracked development files; it is not the final clean
public-revision installation required for registry submission.

A follow-up cache fixture also overwrites the first slot's actual KV/frontier
buffers before rechecking the second slot. The later frozen-source rebuild
includes this stronger isolation check and passes all 11 tests above.

All three binaries ran through a private runtime using `runtime-test`. These
results do not establish full-model numerical agreement, complete generation,
semantic memory quality, HTTP serving, persistent-cache restart behavior or
performance. Those gates remain separate below.

The metadata report retains the original config, test-source and executable
SHA-256 values with its exact invocation. Other early operator/cache results
must be tied to the final executable/source hashes before being used as
release evidence. The final source and binary are not inferred from a current
working directory after a test has run.

## Acceptance gates

1. Install the module against the exact host SDK. Metadata, provider discovery
   and model lock validation must pass. Record the module and source digests.
2. Compare tokenization, detokenization and rendered chat token IDs with the
   unchanged reference, including multilingual input, Unicode role markers,
   empty messages, system prompts, reasoning settings and assistant prefixes.
3. Check native operators against independent FP32/BF16 references, including
   all BF16 activation encodings, Q/K normalization, rotary positions, router
   near-ties and the distinction between expert selection and mixture weights.
4. Capture real checkpoint stages: embedding, every layer, router indices and
   weights, routed and shared expert results, final normalization and logits.
   Fix failures against the original reference; do not modify an oracle to
   accept a candidate. Record every tolerance and the worst measured error.
5. Generate complete independent cases with the original BF16 checkpoint.
   Compare input IDs, generated IDs and actual EOS. Include extraction,
   reconciliation, corrections, negation, attribution, dates and multilingual
   facts. Output parity and semantic correctness are separate measurements.
6. Run the cache test: byte-exact KV/frontier round trip, arbitrary piece
   order, incomplete-load failure, failure latch and reset, repeated restore,
   independent sessions, malformed geometry/positions and mutation guards.
7. Qualify HTTP serving: greedy and seeded output, SSE/nonstream agreement,
   JSON constraints, EOS and length stops, request cancellation/retry, concurrent
   request isolation, unchanged-prompt RAM reuse and disk restore after a
   process restart. Every advertised execution plan needs independent checks.
8. Record measured latency, first-token latency, decode rate, complete-request
   rate, context, concurrency and resident memory on fixed public inputs.
   Compare against the reference on the same weights and settings. Only after
   the implementation works, add Gufo Hy4 and the retained prior Hy-Memory
   runner as separately labeled comparisons.
9. Validate a clean source release using only declared public SDK dependencies,
   no prebuilt third-party binaries, and source/model licenses. Install it from
   its immutable public revision, compute the registry digest from a fresh
   checkout, then run registry index/check/verify before requesting review.

## Cache test

`hymemory_session_test` is a small real-GPU test that does not load model
weights. It checks the public adapter contract, including malformed restore
negative controls. Run it in an isolated runtime on the test host. The test
must finish external corruption writes before beginning restore: default HIP
stream writes do not order themselves against a session's nonblocking stream.

Model-dependent tests must use an immutable checkpoint and retain their exact
prompt IDs, settings, complete generated IDs, stop reason, reference revision,
binary digest and source revision. Timings gathered while observing every
stage are correctness evidence, not headline speed measurements.

## Reproduce the checks

Build the declared tests with the matching Gufo development environment and
run them on the target GPU in an isolated runtime. Model-dependent probes
accept an explicit checkpoint directory; the independent teacher capture is
`tools/capture_reference.py`. Compare raw tensors with
`tools/compare_forward.py` and complete generations with
`tools/compare_generation.py`. The production serving checks use
`tools/serving_check.py` against an installed module and the unchanged
`tests/fixtures/generation-reference.json`.

The compact record reports measured results rather than embedding private
paths or raw machine logs. Publication notes and the registry submission must
name their exact public revision and native installation digest. Earlier
failures remain described in [EXPERIMENTS.md](EXPERIMENTS.md).
