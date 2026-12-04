# Qualification

Target: Gufo v0.39.0, commit
`ca42c1761cc900cd823961e58d9c02ee9bf86133`, extension API 0.3.65,
on Linux x86-64 AMD Strix Halo (`gfx1151`). The model revision is
`64a460a94d5498b7316fb02395c72d01c47a7347`.

The source is being implemented. No quality, speed or complete serving
qualification is claimed until the corresponding evidence below is recorded.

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

## Release record

Pending. Replace this section with the actual commands and compact results
from the qualified release. Keep failed experiments and earlier unqualified
runs distinguishable from the final source and binary.
