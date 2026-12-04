# Hy-Memory BF16 and Q8 writer evaluation

The native BF16 extension is working and faithfully reproduces the original
Transformers model on all eight tested SDK writer answers. Higher weight
precision did not remove the chronology and ownership failures in these cases.

This evaluation uses four extraction and four reconciliation calls with
fictional data, the unchanged published Tencent SDK prompts, greedy no-think
controls, seed 0, context 16,384, output cap 2,000 and prompt reuse disabled.
Every first response is retained. It tests isolated memory writing, without
SDK retrieval, repair or postprocessing. It is not a general model ranking.

The evaluated native implementation is [v0.1.1 at `5106215`](https://github.com/mecattaf/hy-memory-gufo-extension/tree/510621531346d37436ec277a2c2625134802a1cb).
Its eight API contents match the unchanged Transformers reference exactly;
all 396 generated IDs in the separate six-case numerical check also match.
See [qualification](QUALIFICATION.md) for the numerical and serving scopes.

| Model and runtime | Single parseable JSON values / 8 | Required complete JSON fences / 8 | One observed 2048-input/128-output request |
| --- | ---: | ---: | ---: |
| Original BF16, Transformers 5.23 | 7 | 0 | 20.89 s |
| Original BF16, native Gufo 0.1.1 | 7 | 0 | 10.80 s |
| Official Q8_0, retained llama.cpp 0.9 Vulkan | 6 | 0 | 3.74 s |
| Official Q8_0, current llama.cpp 1.0 Vulkan | 6 | 0 | 3.71 s |
| Official Q8_0, current llama.cpp 1.0 ROCm | 7 | 0 | 4.27 s |

Times are individual native-curl observations after one explicit warmup,
with 2,048 freshly processed prompt tokens, 128 generated tokens and no
prompt-cache reuse. Temperatures differed substantially across runs; these
are not statistically qualified speed comparisons. Raw counters, runtime and
model hashes, controls and thermal limitations are in the [evidence record](artifacts/sdk8-hy-memory-20261204.json).

The original BF16 and every Q8 arm reverse the supplied residence chronology,
mutate another owner's Cedar memory, and unnecessarily update an exact tea
record duplicate. They retain the basic allergy, diet and profile facts, but
also extract acknowledgements or repeat historical information. The ROCm Q8
speaker case correctly separates the named person Mina from the nameless AI;
the BF16 and Vulkan answers conflate them. These are case-specific audited
findings, not an aggregate score or a universal ordering of backends.

All reconciliation outputs violate the prompt's required array-root shape.
That and missing fences are reported separately from semantic correctness:
the inspected native SDK parser accepts some direct objects and wrappers,
and can attempt JSON repair. Parser acceptance or end-to-end memory ingestion
was not executed by this writer diagnostic.

All three Q8 arms use the same official Tencent file, including the artifact
retained from the earlier trial. The old executable runs on today's host with
controlled 16k context; this does not reproduce the earlier full pipeline or
its historical kernel/graphics stack. BF16 versus GGUF also changes runtime
and activation/KV arithmetic, so differences cannot be attributed to weight
precision alone. Blind review and a separate audit used the frozen rubric;
original prompts and outputs were not rewritten to improve results.
