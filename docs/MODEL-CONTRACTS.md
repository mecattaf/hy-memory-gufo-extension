# Hy-Memory model contract

The provider targets [Tencent Hy-Memory 30B-A3B](https://huggingface.co/tencent/Hy-Memory-30B-A3B/tree/64a460a94d5498b7316fb02395c72d01c47a7347),
revision `64a460a94d5498b7316fb02395c72d01c47a7347`. It is a text memory
writer trained for fact extraction and reconciliation. It supplies text to an
external memory framework; the model itself is not a persistent memory store.

## Precision

The input is the publisher's original safetensors checkpoint. Ordinary model
weights retain their BF16 representation. Router gate weights are losslessly
upcast from the checkpoint's BF16 to FP32 for the routing projection; the
original FP32 expert correction bias retains FP32. There is no GGUF
conversion, embedding quantization, or quantized expert path in this provider.
Routing logits use FP32. Expert products, routed
accumulation and the output head follow the pinned eager implementation's
BF16 behavior; the configured final routed-plus-shared addition uses FP32
before conversion back to BF16. Exact arithmetic and parity are acceptance
gates, not a claim implied by the BF16 weight format.

Cached one-query attention uses the pinned Torch layout for the probability
times value multiplication: repeated, contiguous value heads and one batched
hipBLASLt call. Mathematically equivalent grouped strides can select a
different reduction and change a BF16 result. Whole-prompt attention keeps
its separately qualified layout.

`models.lock.json` records every downloaded file's immutable revision, size,
and SHA-256 using Gufo's model-lock generator. It includes the original
configuration, 51 weight shards and their index, tokenizer, chat template,
and weight license. The installer lock contains 57 files totaling
60,142,902,199 bytes. The research acquisition also retains the original
9,184-byte README: 58 files totaling 60,142,911,383 bytes. Model weights are
not bundled in the extension source.

File-backed startup uses Gufo's public `WeightUpload` service with borrowed
handles from the original mappings. It reads into bounded staging buffers
and copies the original BF16 tensor ranges, including packed expert slices.
The initializer waits for all queued transfers before returning, and failure
paths drain transfers before their destination buffers are destroyed. Small
FP32 router conversions retain their synchronous upload path. Full-file
content hashing and its ordered cache identity reduction are unchanged.

## Architecture

- 48 decoder layers; width 2,048; vocabulary 120,832.
- Standard causal grouped-query attention at every layer: 32 query heads,
  four key/value heads, 128 values per head. Query projection width is 4,096,
  which differs from the residual width.
- Per-head query/key RMS normalization precedes rotary position embedding.
  RoPE uses the checkpoint's `rotate_half` order and theta 11,158,840.
- Layer 0 has a dense SwiGLU FFN of width 6,912.
- Layers 1–47 have 128 routed experts, top eight per token, and a shared expert.
  The actual tensor widths are checked from the checkpoint; the configuration
  contains both `expert_hidden_dim = 768` and `moe_intermediate_size = 1536`,
  which must not be treated as interchangeable. Published tensor geometry is
  authoritative: the reference adapter corrects shape/key compatibility while
  retaining the pinned eager arithmetic.
- Router selection uses sigmoid scores plus a per-expert correction bias.
  The correction bias chooses expert indices only. Mixture weights come from
  the unmodified scores, are normalized across the selected experts, and use
  the checkpoint scaling factor 2.826. FP32 bias must not be rounded to BF16.
- Embeddings and output head are untied. No trained MTP heads are published
  (`num_nextn_predict_layers = 0`). No speculative decoder is advertised.

Hy4 Flash's MLA, hyperconnections, Engram, vision and DFly2 are separate
architectural features. Its extension is a serving and engineering reference;
those features are not inferred for Hy-Memory.

## Reference compatibility

The reference uses Transformers 5.23.0. Its HYV3 implementation file matches
the published version byte-for-byte, SHA-256
`be3ad5370ee840e56c1943331f223403eb9bc89f67d959481b59e03834dddfc8`.
Loading changes the in-memory expert width from `moe_intermediate_size = 1536`
to the original checkpoint's `expert_hidden_dim = 768`; checkpoint names are
mapped to the corresponding existing modules. This is a shape/key
compatibility adapter, with no replacement weights or changed forward
arithmetic. Observer-instrumented teacher captures are checked against the
previous frozen teacher capture separately from native-versus-teacher parity.

The checkpoint configuration includes `enable_lm_head_fp32 = true`, but the
inspected HF/vLLM forward implementations do not apply that flag to the head.
The baseline therefore follows their actual BF16 projection behavior. It does
not silently promote the head and present changed logits as unchanged
reference output. The reference report must state the exact library revisions
and every shape/key adaptation applied to load the original checkpoint.

FP32 expert combination also needs care: the configured flag describes the
final routed-plus-shared addition. It does not imply that the pinned HF eager
implementation accumulates every routed expert in FP32. Any alternative
accumulation or output-head precision is a separate numerical variant that
requires its own evidence.

The model head has 120,832 rows; the original tokenizer defines 120,818
usable token IDs. Serving masks the unused output tail by sampling only the
original tokenizer's range. Raw logit captures retain all 120,832 rows, and
the independent generation reference applies the same explicit output mask.

## Prompt and sampling

The original tokenizer and chat template define framing. The template already
adds the BOS marker, so rendering and encoding must not add another BOS. The
memory-writing default is greedy decoding and the template's `no_think`
reasoning mode. The expected assistant prefix includes an empty completed
reasoning span. Token IDs, Unicode markers, whitespace and template branches
are checked independently against the pinned reference.

The provider is text only. Tool use, image input, and audio input are not
advertised. Structured JSON generation uses Gufo's existing constraint support
and is qualified through the HTTP interface separately from ordinary greedy
output. Framework-supplied extraction and reconciliation prompts remain part
of each request.

## State and caching

Each request owns a Gufo-accounted session: BF16 key/value rows for every
layer, the final hidden row, FP32 logits, token position and prompt boundary.
The cache adapter exposes those as independent components and uses the public
mutation guards before overwriting or releasing state. Shared weights do not
share mutable request state.

A checkpoint is usable only after all declared bytes have been loaded and its
metadata agrees with every restored component position and the model geometry.
Failed or incomplete restoration latches the slot invalid until explicit
invalidation resets it. Cache identity includes model file identity, context
capacity and the numerical profile. Profile `hymemory-bf16-v2` excludes
frontiers produced before the cached-attention correction; the unchanged
component byte layout retains state ABI `hymemory-bf16-v1`. Disk encoding uses
the same component contract as RAM encoding.

The initial numerical contract uses one target prefill partition, matching a
batch-one reference. Incremental prefill or prefix extension is enabled only
when independent output checks establish the corresponding arithmetic
contract. Cache reuse must respect the runner's declared continuation policy.

## Context and resource admission

The publisher configures 262,144 positions. A supported position range is not
a promise that every length fits the device or the initial attention scratch
layout. Gufo's context setting and measured resource admission bound each
request. Large-context correctness and throughput are reported only after
separate tests.

Device scratch buffers keep their lifetime maximum capacity. Growing a buffer
releases its old HIP allocation before requesting a replacement, so admission
does not miss a transient old-plus-new attention allocation. For the pinned
CLR 10.1 runtime, the documented `hipFree` call already synchronizes device
work; no extra synchronization service or retry loop is needed. A failed
replacement leaves an empty buffer and propagates the allocation failure.
Nonthrowing cleanup reports HIP/hipBLAS failures through Gufo's public cleanup
helper. These source-level contracts need the final frozen-artifact tests.

FastFlowLM's 16k context and HRX 1,024-token prefill chunks belong to its NPU
implementation. The HRX cap avoids an NPU dispatch timeout; it is not copied
as a model limitation or a GPU requirement.

## References

- [Original checkpoint configuration](https://huggingface.co/tencent/Hy-Memory-30B-A3B/blob/64a460a94d5498b7316fb02395c72d01c47a7347/config.json)
- [FastFlowLM implementation](https://github.com/ROCm/FastFlowLM/tree/1c223b37cb5e68c18421eb0512764e341bd9d7c4/flm-dev-kit/FLM_DLL/detail/hy_mem_npu)
- [FastFlowLM converter's model-specific contracts](https://github.com/ROCm/FastFlowLM/blob/1c223b37cb5e68c18421eb0512764e341bd9d7c4/flm-dev-kit/FLM_Q4NX_Converter/q4nx/models/hy_mem.py)
- [Hy4 Flash reference extension](https://github.com/franzmoca/hy4-gufo-extension)
- [Gufo extension API](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/docs/extension-api.md)
