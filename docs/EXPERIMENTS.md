# Implementation experiments

These records preserve failed intermediate results and their causes. Release
status and the final supported scope belong in [QUALIFICATION.md](QUALIFICATION.md).
The reference uses the original BF16 checkpoint and the pinned, unchanged
Transformers implementation, with the documented expert-width compatibility
adaptation. None of the changes below widens a numerical tolerance.

## First two layers

| Input and intermediate result | Cause established from captured tensors | Change and observed result |
| --- | --- | --- |
| Three tokens: 5 of 12,288 first-layer attention outputs differed. Q/K projections, normalization, RoPE, and BF16 probabilities matched. | The custom PV reduction differed from the reference vendor BMM. | Native hipBLAS strided batched PV makes the captured stages and all 362,496 logits match exactly. |
| Complete 100-token quickstart: 6 first-layer QK scores differed after the PV change. | Custom QK reduction order differed from reference BMM. | Native hipBLAS QK makes every captured first-layer score match. |
| The same input then had 2 differing BF16 attention probabilities. | The reference persistent softmax accumulates strided values within a warp before its XOR reduction; the initial implementation combined block-wide partial sums differently. | Matching the pinned warp reduction makes all captured attention stages match. |
| The same input had 319 of 800 FP32 router weights differ by at most 2.3841858e-7; all router logits and selected IDs already matched. | The reference eight-value sum uses an adjacent-pair tree, rather than a serial sum. | Matching that tree makes all router weights match exactly, including their expert-ID association. |
| Routed FFN output still differed after router parity. | The reference computes each routed expert's packed gate/up projection as one 1,536-wide GEMM. Separate 768-wide projections select different vendor arithmetic. | Losslessly packing the original gate/up weights reduces the remaining MoE-output differences from 209 to 10 values. Shared-expert output is exact. |
| Thirteen routed-aggregate values remained different, all in token row 99. | The reference gathers expert inputs in top-k-rank, then token order. Token-first gathering changes their vendor-GEMM row positions. | Matching the reference gather order removes the remaining differences. All 40 common captured stages and 12,083,200 logits match exactly. |

The final short-path binary also matches all 38 common stages and all
15,587,328 logits for the 129-token boundary input. Its three-token recheck
matches all 38 common stages and every logit. These are bounded, two-layer
checks, separate from full-model generation qualification.

## Model-free attention oracle

The initial test used a CPU serial softmax and matrix accumulation as an exact
oracle for arbitrary synthetic inputs. That oracle does not reproduce the
pinned Torch GPU operator's FP32 reduction and vendor BMM behavior. One failed
nonuniform result was approximately `-0.061523` versus the CPU's `-0.062500`.

An intermediate diagnostic printed a vendor cancellation residual as
`-0.000000`, which initially suggested signed zero. Recording the BF16 word
corrected that interpretation: word `45824` represents
`-2.9802322387695312e-8`. A nonzero cancellation residual needs an actual GPU
oracle; it cannot be resolved by declaring signed zeros equivalent. This
observation is retained rather than dismissed as a tolerance issue.

The corrected test keeps both independent checks:

- Positive, uniform-attention inputs provide an analytic causal/GQA mapping
  check away from exact cancellation. Numerical BF16 values must match
  exactly; there is no absolute or relative tolerance.
- The original nonuniform, signed inputs use a frozen result produced solely
  by untouched Torch operations. Every output byte must match, including
  cancellation behavior.

The 3,072-byte fixture and its provenance are in
[eager_attention_gfx1151.json](../tests/fixtures/eager_attention_gfx1151.json).
The independent [generator](../tests/capture_attention_fixture.py) records
the input hashes, its own source hash, Torch version/commit and GPU. Fixture
SHA-256 is `ed0c3cc95627f623611ef0b11d5ee7069fa158f59b94dac7acfb40bd9f25aea6`.
The exact frozen-Torch test and the analytic check both pass.

## Longer-context boundary

The initial 2,049-token two-layer check is a retained failure. Embeddings
match, but 224,897 of 4,196,352 first-layer output values differ. Last-token
logit relative L2 error is approximately `0.004616`.

This crosses the reference softmax dispatch boundary at 2,048 keys. The
pinned ROCm build chooses its 512-thread, ILP-4 fast kernels above that
boundary, with `__expf`, shuffle-down block reduction and inverse-sum
multiplication. The CUDA-only 1,024-thread/register branch does not describe
the pinned ROCm build. Qualification of the replacement remains a separate
gate; short-path parity does not establish longer-context parity.

The first candidate for that ROCm branch also fails the unchanged 2,049-token
reference: 205,668 first-layer output values differ, with maximum absolute
error `0.0078125`; last-token logit relative L2 error is approximately
`0.004526`. Rows 0 through 819 of the first-layer output match exactly, and
the first differing row is 820. Candidate math source SHA-256 is
`d190b950714d173d39f49cf8292ff1886ec3c2ed0dbf3eba61fe431bdfc50ed5`.
This establishes a failed candidate, not the cause of the remaining error.
Selected query, key, rotary, score and probability observations are the next
localization gate.

A separate CPU-only audit found one inverse-frequency difference between the
original Torch vector expression and scalar `powf` construction: frequency
index 48 has FP32 bits `917359450` in Torch and `917359449` with scalar libm.
Using the same CPU trigonometric operations, that difference first changes a
BF16 sine at position 573. This is a concrete setup discrepancy; its role in
the observed GPU outputs must be established from the actual model buffer
and captured rotary tensors before changing the implementation.

Selected traces then localized the first remaining difference to PV. Every
selected first-layer score and BF16 probability matched, and a follow-up
capture proved the complete 2,049-by-512 value projection matched too. A
fixed-input probe preserved the original GEMM dimensions while comparing
the vendor paths: both token-major and head-major hipBLAS produced the same
12 differing outputs among 28,672 selected values; both hipBLASLt layouts
matched every value. The pinned Torch source first tries hipBLASLt for this
BF16 BMM, with an 80 MiB workspace preference and default ROCm alignment
attributes. Switching native PV to a cached Lt plan with the existing
token-major storage needs no additional GPU scratch.

That PV candidate matches all five full 2,049-token states, including both
layer outputs and every last-token logit. The selected trace retains one
different rotary scalar in the second layer, at position 573, head 5,
dimension 48; its normalized query inputs match exactly. The unchanged
100-token control still matches all 40 stages and 12,083,200 logits.

The actual teacher inverse-frequency buffer matches the independent CPU
capture byte for byte: SHA-256
`fb848783e4523a7300eb0834a82ed2ca056077d5a032d4e359e2bf47f70f9b61`.
The next candidate retains those 64 derived FP32 bit patterns as readable
released-profile constants, with a CPU-only generator and JSON provenance.
Generic in-memory test profiles retain their explicit CPU formula.

Independent source review also found that aligned widths such as 2,052
use a distinct ROCm Gmem traversal: the final four values stay together in
one thread's vector instead of becoming four scalar-tail contributions.
The candidate follows that dispatch too. Its rotary and aligned-width
GPU checks were kept as separate gates; neither was inferred from the
earlier 2,049-token result.

Both later bounded gates pass: the frequency-profile candidate matches all
40 common selected stages and the five full 2,049-token states/logits; the
2,052-token aligned-width control matches all five full states/logits.
The latter used native math source SHA-256
`0a6c4f6ddc08dd5c4fe6a0be9e9fd501fb0ce2f62e03445d494192613be98660`
and eval binary SHA-256
`606fcb9bffcf1576aa66526b3197d8532fd10603566e5115a8cf5035428deeb1`.
These are two-layer gates, not a 16,384-token or full-model generation claim.

The precision-cleaned 4,097-token control also matches all five full states
and last-token logits. Its first 16,384-token run completed without an
allocation or synchronization error, but failed numerically: 33,439,332
first-layer values differ, starting at row 0, with relative L2 `0.469460`;
last-token logit relative L2 is `0.688480`. Embeddings match exactly. Failed
native math source SHA-256 is
`d74be20b8fed1e2e4ed7a5c1e95b3f75c12b70a4e47229622de62079313861fd`;
its module, raw tensors and unchanged teacher are retained.

The custom kernels used 64-bit element indexing, but the scale/mask launch
still requested `2^33` work-items on one axis. The exact installed CLR 10.1
source rejects any per-axis global size above `UINT32_MAX` before dispatch,
returning `hipErrorInvalidConfiguration`. Checking launch status only at the
end of the whole forward failed to expose this earlier rejected pass.

The candidate splits that pointwise launch across a grid of 65,536 by 512
blocks, with 256 threads on X. Each global axis fits the runtime limit, and
the device flattens block coordinates with 64-bit arithmetic. A CPU-only
test verifies the largest legal 1D grid, the exact `2^32` boundary, the
`2^33` case and endpoint/index coverage without allocating GPU buffers.
Other 1D wrappers reject oversized axes. Every custom kernel launch now
checks its immediate HIP status; execution remains asynchronous.

The actual GPU acceptance gate then passed: all four full hidden states and
last-token logits match the unchanged 16,384-token teacher bit for bit. This
confirms the rejected scale/mask launch caused the failure; the existing Lt
layout works at this size. No tolerance or oracle arithmetic was changed.

## Cached decoding

The full five-case PV-only replay produces exactly the teacher's decoded
answers and reaches actual EOS in every case. Strict token parity still
fails: quickstart emits 70 IDs versus 68, first differing at index 14;
no-inference emits 57 versus 56, first differing at index 15. Temporal,
multilingual and multiturn IDs match exactly. Identical decoded text does
not satisfy this strict numerical gate.

The next diagnostic forces the unchanged full-model teacher's token prefix
into both caches and observes a single query after identical history. A
one-token prefix isolates the transition from the already qualified prompt;
a 14-token prefix inspects the quickstart divergence. Comparison requires
matching complete prompt IDs, forced prefix IDs, the captured token and its
absolute cache position. Full cached K/V tensors are observed before eager
attention. The oracle's arithmetic and frozen generation outputs remain
unchanged.

The first-update control localized the remaining error before any cache
history drift: normalization, projections, rotary outputs and complete
cached K/V tensors matched, but one of 3,232 first-layer scores differed
(`7.8125` versus `7.78125`). A fixed-input QK probe reproduced that exact
single difference with either hipBLAS storage layout. All tested hipBLASLt
layouts matched the unchanged teacher. The independent fixed-input cached
PV check matched for every variant, so no additional materialization or PV
change was needed.

Using cached Lt plans for QK as well as PV makes both forced-prefix controls
match all 44 common stages and every one of their 120,832 logits exactly.
The 100-token prefill control still matches all 40 stages and 12,083,200
logits; the original frozen Torch operator fixture and all 11 session/cache
checks pass with freshly linked binaries. Native math source SHA-256 is
`197b630e45076bd7296fc4ebccf5666fafed186d866b213fb023bf30cd92b6a0`;
the captured eval binary is
`102b9b02b5b9150264c91ff4f9f4fae597d01bc0dad7139c56b6ef3892564ef5`.
The same explicit 80 MiB workspace serves all Lt operations; no new GPU
scratch or ordinary BLAS handle is needed. The later frozen source
`174b824` passes all 237 generated IDs across the five complete cases,
including actual EOS, and its full-model 100-token forward matches all 51
stages and 12,083,200 logits. The first-two-layer 16k gate and installed-module
HTTP suite are recorded separately in [QUALIFICATION.md](QUALIFICATION.md).

## Full-model startup

A frozen full-model runner stopped making input progress after about
56.1 GB of file reads, with about 54 GB of file-backed RSS and high CPU use.
Two bounded backtraces one minute apart showed the same HIP host-to-device
copy waiting for an HSA completion signal inside
`DmaBlitManager::hsaCopyStagedOrPinned`. The caller was the layer-weight
loader. The kernel journal showed no corresponding OOM or GPU reset/fault.
The owned process was stopped with SIGTERM, exit 143, and its failure record
was retained.

An initial suspicion of SHA-256 cost was incorrect: the runner constructs
and uploads its decoder before computing the content identity, and its
ordinary read counters had not reached that hashing pass. The content
identity implementation was therefore left unchanged.

The startup candidate now uses the existing Gufo 0.39 `WeightUpload`
service, also used by Gufo's safetensors loaders. Its bounded file reads and
host staging avoid synchronous copies directly from every mapped expert
slice. Original payload ranges, packed gate/up ordering and lossless FP32
router conversion are preserved. Queued uploads drain before local or
member destination buffers unwind on failure; a failed drain is reported
without replacing the original exception.

CPU validation passes the original configuration, 40 incompatible-config
mutations and eight loader checks, including agreement between mapped tensor
bytes and the native uploader's retained file handle/range. Subsequent
full-checkpoint native runs and both installed-module HTTP server starts
loaded successfully through this pipeline. Their exact numerical and serving
results are recorded in [QUALIFICATION.md](QUALIFICATION.md); startup times
from these correctness runs are not cold-cache speed measurements.

The documented native `HSA_ENABLE_SDMA=0` control remained a separate process
diagnostic. It was not applied as a default or used to change the reference
arithmetic. Failed startup and long-context experiments remain distinguishable
from the qualified source and binaries.
