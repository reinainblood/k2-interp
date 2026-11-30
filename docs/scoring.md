# Scoring and onset-window analysis

## Score v2

`causal.score` uses one teacher-forced forward and now returns per-token
logprobs, entropies, gold ranks, the model-produced mask, and masked aggregate
loss. A `Sample` may set `continuation_loss_mask` for relabelled data; the
original unmasked sum/mean remain unchanged for intervention compatibility.

```sh
k2-interp score sample.json --checkpoint sft_3_1500 --output score.json
```

The response schema is `k2-interp/score-v2/1`. Scoring uses `causal.py`, not the
incremental `runtime.execute` loop.

## Semantic drift replay

Prepare fresh frozen K2Agent drift and non-drift runs of the same task, then
write an annotation file:

```json
{
  "windows": [
    {
      "trial_name": "task-case__drift",
      "control_trial_name": "task-case__control",
      "onset_turn": 17,
      "false_belief": "The conflicting reference can be ignored.",
      "trigger": "known_answer_conflict_rationalized"
    }
  ]
}
```

Build paired router/residual capture specs:

```sh
k2-interp harbor-replay results/diagnosis --stage drift \
  --annotations onset-windows.json --checkpoints sft_3_1500 \
  --run-prefix conflict-a0 --output specs/conflict --window 256
```

The same onset turn is located in both frozen sequences. Each spec carries the
two runs, their exact window bounds, and the false-belief/trigger labels. Generic
`wrong`, `bailed`, or `impasse` outcomes are not onset annotations.

## CPU-only offline analysis

```sh
python scripts/offline_analysis.py baseline.json a0.json a2.json --output analysis.json
```

The output contains masked loss buckets by window role/trigger, per-sample
cross-checkpoint loss curves and deltas, and cosine alignment when records carry
`gradient_feature` and `loss_change`. This path uses CPU JSON/standard-library
math only; no model worker is needed.
