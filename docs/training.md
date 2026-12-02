# K2 Horizon SFT arms

`modal_sft.py` implements the generated-data/control training path on the exact
`sft_3_1500` checkpoint (`cfd157f11804b290c47521311874fa24870c5b1e`).
All resources are explicitly in Modal `FDR`.

## A0 control data

The A0 CPU preparation streams `IFM/SFT-Reasoning` config `3efforts-pretrain`
at revision `4d4dbbe65e478a2ca179c4cce43b5e1f051aacd2`. It accepts only records
with an explicit prompt/response boundary and masks every prompt token out of
the loss. Records are shuffled with seed 42, length-sorted, and packed as whole
documents; there is no cross-document attention. Every batch has a SHA-256
receipt. No Snorkel task, benchmark task, or benchmark trajectory is included.

The initial budget is 100 million input tokens per arm. The implementation does
not silently truncate the budget to fit one function call: Modal's 24-hour
function limit is handled by optimizer/data checkpoints and resumption.

## Attention recipe

- Rank-16 LoRA on all 244 attention q/k/v/o projections, alpha 32, dropout 0.
- BF16 frozen base weights; activation checkpointing with the non-reentrant path.
- Checkpointed 1,024-token chunks for causal cross-entropy, avoiding a single
  full-vocabulary FP32 allocation while preserving the native loss value.
- AdamW: learning rate 3e-4, betas 0.9/0.95, weight decay 0.06, clip 1.0.
- Cosine schedule to 10% of peak with 30 warmup steps.
- Batches bounded at 32,768 input tokens; response-only loss.
- Optimizer/scheduler/data state saved every 250 steps and at completion.
- `merge_attention` merges the final adapter into a standalone full checkpoint.

## Generated A2 data

Upload the selected JSONL to the private FDR data volume, then call
`prepare_generated` with its volume-relative path. Every record must use schema
`k2-drift/sft-record/1` and carry passed hidden-verifier, capture,
answer-hunting, and held-out leak screens plus the leak-report hash.
Preparation validates the exact frozen token IDs, recomputes the model-only
labels and token hash, and refuses to compact or truncate documents above the
training limit. The manifest records every exclusion and both source and batch
hashes. Snorkel tasks, benchmark tasks, and benchmark trajectories are not
accepted.

```sh
modal volume put --env=FDR k2-interp-sft-data selected.jsonl incoming/a2.jsonl
uv run python - <<'PY'
import modal
f = modal.Function.from_name(
    "k2-interp-sft-training-a2v1", "prepare_generated", environment_name="FDR"
)
print(f.remote("a2-rlc-v1", "incoming/a2.jsonl"))
PY
```

Start the resulting arm with `train_attention` using the same prepared run ID
as both `run_id` and `data_run`, then merge it with `merge_attention`.

After each new data increment, deploy a fresh `K2_SFT_APP_VERSION` before
calling `train_attention`. A read-only data mount may not include a manifest
created after the app version was deployed. Verify the manifest and batch
hashes first; a retry on the fresh mount then uses the identical run ID and
training request.

The previous exact-SFT3 feasibility receipt measured 939.4 input tokens/second
at 32,768 tokens per step on eight H200s. This gives about 29.6 hours for 100M
tokens before checkpoint/eval/merge overhead; it is not a claim that the new
driver has already reproduced that throughput.

## Router adapters

The native MoE implementation calls `F.linear` with `self.gate.weight`
directly. A normal PEFT wrapper on `gate` is therefore bypassed. `sft.py`
applies the active LoRA delta while preserving the native split that excludes
router bias from sigmoid weights and uses it only for top-k selection. The
focused test proves exact zero-init equivalence and a nonzero adapter gradient.
The full-weight smoke separately verifies 58 router layers before any router
arm is scheduled.

## Operations

Deploy from a committed branch with the source revision recorded:

```sh
K2_SFT_APP_VERSION=chunked1 K2_INTERP_CODE_REVISION=$(git rev-parse HEAD) \
  uv run modal deploy --env=FDR -m k2_interp.modal_sft
```

Use a new app version after changing implementation code. This prevents a new
call from landing on a warm worker with an older loss/router implementation.

Start CPU A0 preparation and the full-weight router smoke:

```sh
uv run python - <<'PY'
import modal
app = "k2-interp-sft-training"
print(modal.Function.from_name(app, "prepare_a0", environment_name="FDR")
      .spawn("a0-100m-v1").object_id)
print(modal.Function.from_name(app, "router_gradient_smoke", environment_name="FDR")
      .spawn().object_id)
PY
```

Substitute the same app version used for deployment (for example,
`k2-interp-sft-training-chunked1`) in both function lookups.

After preparation and the two-step attention smoke pass, start or resume A0:

```sh
uv run python - <<'PY'
import modal
f = modal.Function.from_name(
    "k2-interp-sft-training-chunked1", "train_attention", environment_name="FDR"
)
print(f.spawn({"run_id": "a0-100m-v1", "data_run": "a0-100m-v1"}).object_id)
PY
```

`latest.json` points only to complete resumable checkpoints; `progress.json`
is a progress report, not a checkpoint. A timed-out invocation is resumed by
submitting the identical request again.
