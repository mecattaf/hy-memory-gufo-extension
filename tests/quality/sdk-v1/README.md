# Published SDK writer diagnostic, version 1

Eight fictional cases exercise the published English Hy-Memory SDK writer
contract: four extraction calls and four reconciliation calls. They check
explicit facts, speaker and owner attribution, negative statements, temporal
anchoring, current-state replacement, late history, compatible detail, and
duplicate suppression. This small corpus is a diagnostic; it is not a
standardized memory benchmark or evidence of a SOTA result.

The three prompt strings are unmodified UTF-8 values from
[Tencent-Hunyuan/Hy-Memory at commit 9737431cf8965124b115f0e26cb0ff1e5cafa323](https://github.com/Tencent-Hunyuan/Hy-Memory/blob/9737431cf8965124b115f0e26cb0ff1e5cafa323/hy_memory/prompts/en.py).
Their exact byte counts, SHA-256 digests, source URLs and SDK call shape are in
`provenance.json`. The selected strings also match current source commit
`d8138b501a755f662a024f7e8eb879613eabf1d3` byte for byte. The upstream prompts
are licensed under Apache-2.0; the license is retained in `source-prompts/`.

`inputs.json` contains fictional source data. `requests.json` contains only
model-visible prompts and common generation controls; it never includes the
rubric. `rubric.json` was fixed before any new responses to these requests.
`manifest.json` hashes the exact payload and each rendered request. Rebuild or
verify deterministically from the repository root:

```sh
python3 tools/build_quality_corpus.py
python3 tools/build_quality_corpus.py --check
```

All dates are fixed. Extraction resolves relative dates from Memory Date
`2026-11-20`, while Current Date remains `2026-12-04`. Reconciliation uses
Current Date `2026-12-04 12:00` and explicit per-memory timestamps. The scripts
never read the clock. Extraction uses the SDK's system/user message pair;
reconciliation uses its empty-system/user pair. Few-shot examples, structural
metadata and an explicit language appendix are disabled. The input is English.

The evaluation deliberately uses greedy decoding, seed 0, no thinking, and a
2,000-token output cap in place of SDK temperature 0.1. This is an isolated
writer test: it does not include SDK retrieval, postprocessing, retries, or
memory-store mutation. Transport adapters may map the output cap and thinking
controls to the runtime's native fields; message content must remain identical.
Record those mappings and the exact submitted body with every run. Do not force
JSON with a grammar or otherwise repair responses.

Run only after native-model generation fidelity is established. Check rendered
token counts and available context before inference: the full SDK instructions
are longer than the short fidelity fixtures. Give every arm the same semantic
messages, dates, output cap and decoding policy, with its own native chat
template. Keep weights, quantization, runtime/build, template/tokenizer identity,
complete raw responses, finish reasons and token IDs where available.

Before grading, assign blind arm aliases and keep the alias key away from the
evaluator. A separate evaluator receives source inputs, the fixed rubric and
unaltered responses. Report parseability, the fenced-JSON contract, retained and
omitted facts, attribution, negation, chronology, operation choices, unsupported
claims and duplicates separately. Do not combine them into a custom SOTA score
or let speed compensate for wrong facts. Accept faithful paraphrases and the
SDK's supported implicit-preference inferences. Cite answer locations and input
evidence for semantic judgments.

No historical private packets, original project material, outputs, model scores
or model identity are included here. Any later rubric change must get a new
version and a separate evaluation run; retain earlier failures unchanged.
