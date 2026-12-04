# Numerical experiments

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
