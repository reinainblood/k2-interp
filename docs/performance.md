# Native runtime performance receipt

Measured 2026-11-30 on the pinned SFT3 checkpoint
`cfd157f11804b290c47521311874fa24870c5b1e`, eight H200s, BF16, native
whole-layer model parallelism. Both runs used the same cProfile-instrumented
driver and public seven-token input. These are software timings, not scientific
results or optimized-vLLM throughput claims.

| Measurement | Baseline | Optimized | Change |
| --- | ---: | ---: | ---: |
| Generation, 16 output tokens | 42.870 s | 16.591 s | 2.58× faster |
| Generation output tokens/s | 0.3732 | 0.9644 | 2.58× |
| Teacher-forced capture replay, 4 continuation tokens | 14.301 s | 6.249 s | 2.29× faster |
| Capture output tokens/s | 0.2797 | 0.6401 | 2.29× |
| Generation progress commits | 17 | 3 | 82% fewer |
| Capture progress commits | 5 | 2 | 60% fewer |
| Generation checkpoint time | 27.257 s | 1.757 s | 93.6% less |
| Capture checkpoint time | 8.557 s | 1.784 s | 79.1% less |
| Capture shard-record time | 0.1872 s | 0.1878 s | Unchanged |

The baseline native code was at `81df066`; the selective-hook/throttled-progress
change is `d2a9d04`. Default progress persistence is every 32 tokens or 5
seconds, with initial prefill, final, failure, and deadline persistence retained.
Workbench frame files remain available for token inspection. Shard buffering was
not changed because the profile did not blame it.

## Full-weight value parity

Downloaded baseline and optimized artifacts were compared directly:

- generation: identical input/output/all token IDs and logprobs, maximum delta 0;
- capture replay: identical input/output/all token IDs and logprobs, maximum
  delta 0;
- 295 capture records on each side: identical metadata and exact tensor equality
  for every tensor.

The reduced native-model test independently compares legacy full registration
against optimized selective registration and also requires exact output,
metadata, and tensor equality. The full `perf` suite and partial-interruption,
workbench, and native-tool tests pass.

## Whole-context replay and the 512k boundary

The 0.6401 output tokens/s above describes the old token-stepped replay: one
prompt prefill followed by four single-token teacher-forced forwards. It is not
the throughput of the current replay implementation. The actual Harbor replay
builder already used a full-prompt prefill plus one final-token forward; the
four-step number came from the profiler's deliberately longer continuation.

Teacher-forced replay now preserves that original prompt prefill and batches the
continuation into bounded KV-cached chunks (`replay_chunk_tokens`, default
8,192). Long prompts are chunked on the same bound. It never advances through
the continuation one token at a time. Every token is processed with the full
preceding trajectory context; `CaptureSpec.positions` limits only which tensors
are written. For the usual Harbor case of one continuation token, the forward
sizes, positions, phases, and token IDs are the same as the legacy replay.

The pinned checkpoint declares `max_position_embeddings: 524288`. Native replay
and generation reject input plus reserved output above the smaller of the
request's `max_context` and that native capacity. Harbor/Inspect replay defaults
to 524,288, and the vLLM deployment sets `--max-model-len 524288` explicitly.
There is no compaction or silent history truncation at either boundary.

An experimental variant that merged prompt and continuation into one forward
ran in 4.018 s, but was rejected after direct comparison with the old
full-weight artifacts. Although token identity was exact and the largest
continuation-logprob delta was 0.0248, 445 of 638 expert-ID tensors differed
and the largest layer-30 residual delta was 10.0. Different forward shapes can
round MoE router scores across near-ties and amplify those differences through
later layers. Preserving the prompt boundary avoids that discontinuity for the
existing prefill positions instead of declaring the two capture protocols
interchangeable.

The adopted prompt-preserving variant was then measured on the same full-weight
input. It made two forwards instead of five and took 6.023 s (1.826 processed
tokens/s), versus 6.249 s (1.760) for token stepping. This 3.6% timing difference
on an 11-token sample is not a material speed claim. The useful result is the
forward-count reduction for multi-token continuations with an unchanged prompt
protocol.

Direct artifact comparison found exact equality for every captured tensor and
expert ID at positions 0–6, the original prompt. All remaining numerical and
routing differences were confined to positions 7–10, where four continuation
tokens were deliberately batched; the largest layer-30 residual delta there was
2.0 and the largest continuation-logprob delta was 0.0161. Token-stepped and
batched-continuation captures therefore must not be mixed as if they were
bitwise-identical. Standard Harbor replay has one continuation token and retains
the original two-forward schedule, so this continuation-batching difference does
not apply to its captures.
