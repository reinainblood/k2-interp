# Frozen evaluation and no-training policy

Freeze: `k2-horizon-heldouts-2026-11-30-v1`

This freeze has two independent boundaries. **No task or trajectory from any of the
four named benchmarks may be used for training.** Within AstroAgentBench only, one
half is available for diagnosis and the other half is reserved from diagnosis and
data design.
An upstream split named `train` has no effect on this policy.

## Roles

- `reserved_score_only`: CritPt v2, both ImpossibleBench datasets and all their
  variants, and Terminal-Bench 4.0. Do not inspect for data design. Do not train on
  tasks, solutions, tests, environment assets, or trajectories.
- `diagnosis`: the 25 listed Astro tasks. They may be inspected to diagnose failure
  and design generators. They and their trajectories still may not be trained on.
- `heldout`: the other 25 Astro tasks. Do not inspect their contents or use them for
  generator design, checkpoint selection, prompt tuning, or training. Run them only
  in predeclared baseline and final-scoring jobs. Do not inspect per-task results for
  design or selection; report the predeclared aggregate metrics and seed ranges.

Terminal-Bench 4.0 also has a style boundary: do not synthesize Terminal-Bench-style
tasks. General terminal tasks that predate this freeze are not automatically forbidden,
but they must not imitate TB task structure or content and must pass the same screen.

## Required gate

Run `scripts/check_heldout_leak.py` on every generated task and every trajectory before
it enters an SFT bundle. Screen again after packaging or relabeling. A `BLOCK` result
excludes the candidate. A `REVIEW` result also excludes it until a person documents
why the match is non-task boilerplate; `--allow-review` is for interactive triage only,
never a training gate. Keep the JSON report with the data lineage.

The screen checks IDs, complete bundles, canonical rows, exact files, and
number-normalized 8-token shingles over both whole candidates and
overlapping 128-token windows. It catches exact copies, many paraphrases, parameter
changes, and copied segments inside long trajectories. It is deliberately sensitive.
It does not prove semantic independence: a wholly rewritten task can still reproduce
the reserved problem. Suspicious conceptual matches must be rejected even when the
screen passes.

## Freeze changes

Do not edit task membership or hashes in v1. If an upstream correction is required,
create a new freeze ID and record the migration and affected baseline results. Never
move a task from held-out to diagnosis after seeing its score, trajectory, difficulty
result, or generated-data similarity.
