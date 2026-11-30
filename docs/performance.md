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
