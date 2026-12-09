# Qualification

Target: Gufo v0.39.0, commit
`ca42c1761cc900cd823961e58d9c02ee9bf86133`, extension API 0.3.65,
on Linux x86-64 AMD Strix Halo (`gfx1151`). The model revision is
`64a460a94d5498b7316fb02395c72d01c47a7347`.

Results below identify the source and artifact actually tested. Numerical
fidelity, serving behavior and semantic memory quality are separate checks;
no superiority claim is made.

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
