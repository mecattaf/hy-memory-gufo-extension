# hymemory 0.1.5 benchmarks: Hy-Memory 30B-A3B BF16

Measured with Gufo's `model-bench` (`tools/bench/model-bench.py`) over HTTP, on
one Strix Halo host, with the extension built into Gufo from this
repository's Git source at the measured commit. The results are in
[benchmarks.json](benchmarks.json) and the configuration in
[artifacts/bench.json](artifacts/bench.json). Positive gain favours Gufo.
**TODO** means unmeasured; rows that cannot be measured are not in the tables
and are explained below, with their reasons in `benchmarks.json`.

- **Model:** `hy-memory-30b-a3b`: the original BF16 safetensors of
  `tencent/Hy-Memory-30B-A3B` at `64a460a9` (pinned in `models.lock.json`, 51
  shards, about 56 GiB), on the host's local NVMe disk. Requests are plain
  text chat completions.
- **Settings:** greedy (temperature 0), seed 1, `--think off`, one session
  (one server with `--sessions 4` for every row of the concurrency table), no
  drafter.
- **Gufo:** v0.46.0 (`bfb658d4`, extension API 0.3.154), built with Nix from
  this repository's own flake with its `gufo` input overridden to that
  revision. The extension needed no source change for this Gufo version.
- **Extension:** `hymemory=0.1.5@a25d46285104a3e428a9dae07bea169c2f9fa199`.
  The release commit differs from it only in the benchmarks files,
  `artifacts/bench.json`, the charts and Markdown.
- **Host:** AMD Ryzen AI MAX+ 395 with Radeon 8060S (gfx1151, 40 CUs), 125 GiB
  LPDDR5X unified memory, Linux 7.4.0, ROCm 10.1.0, power profile `balanced`.
  All tables ran on 2026-12-31, one after another, nothing else on the GPU
  (no other Gufo or llama.cpp server was running and the host's model proxy
  listed no loaded model before the run). The GPU edge temperature was 48 C at
  the start and 49 C at the end of the run; the tables did not wait for a
  lower idle temperature. Other jobs ran on the host's CPU at times, and its
  load was not recorded. No download was running.
- **Repetitions:** one discarded warm-up, then three timed repetitions
  (mean ± sd) for every row.
- **Contexts:** the extension admits a context by its attention scratch.
  A 35,456-token context needs 82 GiB of per-session state beside the 56 GiB
  of weights and does not load on this 125 GiB host; 27,000 tokens loads.
  The tables therefore run at 19,072 tokens (single user, loading), 4,096
  (concurrency) and 21,120 (memory).

## What was not measured

- **Depths 4,096, 16,384 and 32,768.** A depth is a cached prefix, and
  model-bench could not establish one: at each of 4,096 and 16,384 the
  measured turn reported no cached tokens and the whole prompt as new, in four
  attempts. Depth 32,768 also needs the 35,456-token context that does not
  load. These rows are `unsupported` in `benchmarks.json`. Only depth 0 is in
  the table, so the pp column is the prefill rate of a 2,048-token prompt from
  an empty cache.
- **Two and four concurrent users.** The runner serializes model execution
  across sessions. model-bench's figure, the sum of each request's own decode
  rate, came out at 28.97 and 57.99 tok/s, exactly two and four times the
  single-user rate, which is not throughput. The server log shows four
  concurrent 128-token requests each taking about 35 s, which is about 14.5
  tok/s in total, the single-user rate. Both rows are `unsupported` rather than
  published; the 14.5 tok/s is read from the server log, not a stored result.
- The llama.cpp reference (its columns say TODO), concurrency above 4, depths
  above 16,384, quality, and the speculative tables (the model has no
  drafter).

## Single user, autoregressive

pp2048 / tg128 from an empty cache (depth 0), context 19,072 tokens.

<!-- bench:single-ar -->
| Hy-Memory 30B-A3B BF16 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1059.23 ± 1.90 | TODO | TODO | 14.51 ± 0.01 | TODO | TODO |
<!-- /bench -->

![Single user, autoregressive](artifacts/charts/single-ar.svg)

## Multiple users, autoregressive

Same pp2048 prose prompt, tg128, context 4096 per user. One user only: see
"What was not measured" for two and four.

<!-- bench:multi-ar -->
| Hy-Memory 30B-A3B BF16 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 14.50 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Loading time

One session, context 19,072 tokens. Cold model files to HTTP readiness: the
file pages were dropped with `echo 3 > /proc/sys/vm/drop_caches` before each
launch, and the files were read from local NVMe (three launches). Libraries
and the module were not cold.

<!-- bench:loading -->
| Hy-Memory 30B-A3B BF16<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| BF16 | 37.40 ± 0.02 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

Peak device-global HIP memory in use (`hipMemGetInfo`, total minus free,
sampled every 250 ms) while the workload ran, autoregressive, context 21,120
tokens, one session. The second workload is a 16,384-token prompt from an
empty cache, because a 16K prefix cannot be cached; the runner prefills whole
prompts, so its attention scratch grows with the prompt.

<!-- bench:memory -->
| Hy-Memory 30B-A3B BF16 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 61.00 | TODO | TODO |
| pp16384 + tg128 | 76.77 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
