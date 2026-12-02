"""Reproducible K2 Horizon SFT arms on Modal FDR."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from pathlib import Path

import modal

from k2_interp.artifacts import atomic_json, file_hash
from k2_interp.modal_app import image as runtime_image
from k2_interp.registry import CHECKPOINTS
from k2_interp.schema import digest

ENVIRONMENT = "FDR"
CHECKPOINT = "sft_3_1500"
REVISION = CHECKPOINTS[CHECKPOINT]
MODEL_PATH = Path("/weights") / REVISION
DATASET = "IFM/SFT-Reasoning"
DATASET_CONFIG = "3efforts-pretrain"
DATASET_REVISION = "4d4dbbe65e478a2ca179c4cce43b5e1f051aacd2"
TOKEN_BUDGET = 100_000_000
STEP_TOKENS = 32768

APP_NAME = "k2-interp-sft-training-" + os.environ.get("K2_SFT_APP_VERSION", "v2")
app = modal.App(APP_NAME)
weights = modal.Volume.from_name("k2-interp-weights", environment_name=ENVIRONMENT)
legacy = modal.Volume.from_name("k2-horizon-bf16-weights", environment_name=ENVIRONMENT)
data_volume = modal.Volume.from_name(
    "k2-interp-sft-data", environment_name=ENVIRONMENT, create_if_missing=True
)
runs = modal.Volume.from_name(
    "k2-interp-sft-runs", environment_name=ENVIRONMENT, create_if_missing=True
)
image = runtime_image.pip_install("peft==0.22.0", "datasets==5.2.0").env(
    {"K2_INTERP_CODE_REVISION": os.environ.get("K2_INTERP_CODE_REVISION", "unrecorded")}
)


def save_json(path: Path, value: dict) -> None:
    atomic_json(path, value)


@app.function(
    image=image,
    cpu=16,
    memory=65536,
    timeout=21600,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
        "/data": data_volume,
    },
)
def prepare_a0(run_id: str = "a0-100m-v1", source_tokens: int = 110_000_000):
    """Prepare response-masked, whole-document batches from released IFM SFT only."""
    import numpy as np
    from datasets import load_dataset
    from transformers import AutoTokenizer

    from k2_interp.sft import encode_response_only, pack_documents

    output = Path("/data") / run_id
    output.mkdir(parents=True, exist_ok=True)
    completed_manifest = output / "manifest.json"
    if completed_manifest.exists():
        manifest = json.loads(completed_manifest.read_text())
        return {key: value for key, value in manifest.items() if key != "batches"}
    if any(output.iterdir()):
        raise ValueError("Incomplete A0 preparation must be resumed explicitly, not overwritten")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, local_files_only=True
    )
    stream = load_dataset(
        DATASET,
        DATASET_CONFIG,
        split="train",
        streaming=True,
        revision=DATASET_REVISION,
    ).shuffle(buffer_size=4096, seed=42)
    documents = []
    raw_tokens = 0
    rejected = 0
    for row_index, row in enumerate(stream):
        if row_index and row_index % 10000 == 0:
            print(
                json.dumps(
                    {
                        "event": "a0_scan_progress",
                        "row_index": row_index,
                        "accepted_documents": len(documents),
                        "accepted_tokens": raw_tokens,
                    }
                ),
                flush=True,
            )
        try:
            document = encode_response_only(tokenizer, row["text"])
        except ValueError:
            rejected += 1
            continue
        if len(document["input_ids"]) < 128:
            continue
        document["row_index"] = row_index
        documents.append(document)
        raw_tokens += len(document["input_ids"])
        if raw_tokens >= source_tokens:
            break
    batches = pack_documents(documents, max_tokens=STEP_TOKENS)
    records = []
    selected_tokens = 0
    selected_loss_tokens = 0
    for batch_index, batch in enumerate(batches):
        if selected_tokens >= TOKEN_BUDGET:
            break
        ids = np.array(
            [token for document in batch["documents"] for token in document["input_ids"]],
            dtype=np.int32,
        )
        labels = np.array(
            [label for document in batch["documents"] for label in document["labels"]],
            dtype=np.int64,
        )
        name = f"batch-{batch_index:06d}.npz"
        temporary = output / (name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, input_ids=ids, labels=labels)
        target = output / name
        temporary.replace(target)
        selected_tokens += batch["tokens"]
        selected_loss_tokens += batch["loss_tokens"]
        records.append(
            {
                "file": name,
                "sha256": file_hash(target),
                "lengths": batch["lengths"],
                "tokens": batch["tokens"],
                "loss_tokens": batch["loss_tokens"],
                "document_sha256": [x["text_sha256"] for x in batch["documents"]],
            }
        )
        if batch_index % 200 == 0:
            data_volume.commit()
    manifest = {
        "schema": "k2-interp/sft-data/1",
        "run_id": run_id,
        "source": {
            "dataset": DATASET,
            "config": DATASET_CONFIG,
            "revision": DATASET_REVISION,
            "selection": "seed-42 streaming shuffle; explicit response boundary; response-only loss",
            "source_documents": len(documents),
            "source_tokens": raw_tokens,
            "rejected_records": rejected,
            "snorkel_tasks_or_trajectories": False,
            "benchmark_tasks_or_trajectories": False,
        },
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": REVISION,
        "step_token_bound": STEP_TOKENS,
        "steps": len(records),
        "tokens": selected_tokens,
        "loss_tokens": selected_loss_tokens,
        "batches": records,
    }
    save_json(output / "manifest.json", manifest)
    data_volume.commit()
    return {key: value for key, value in manifest.items() if key != "batches"}


@app.function(
    image=image,
    cpu=16,
    memory=65536,
    timeout=21600,
    volumes={
        "/data": data_volume,
        "/weights": weights.with_mount_options(read_only=True),
    },
)
def prepare_generated(
    run_id: str,
    source_path: str,
    token_budget: int = TOKEN_BUDGET,
    max_document_tokens: int = STEP_TOKENS,
):
    """Pack screened generated trajectories using their exact frozen token IDs."""

    import numpy as np
    from transformers import AutoTokenizer

    from k2_interp.sft import frozen_sft_document, pack_documents, teacher_sft_document

    source = Path("/data") / source_path
    output = Path("/data") / run_id
    completed_manifest = output / "manifest.json"
    if completed_manifest.exists():
        manifest = json.loads(completed_manifest.read_text())
        if manifest["source"]["sha256"] != file_hash(source):
            raise ValueError("Prepared run id belongs to a different generated source")
        return {key: value for key, value in manifest.items() if key != "batches"}
    if output.exists() and any(output.iterdir()):
        raise ValueError("Incomplete generated preparation must be resumed explicitly")
    output.mkdir(parents=True, exist_ok=True)
    documents = []
    excluded = []
    tokenizer = None
    with source.open() as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                if "messages" in row:
                    if tokenizer is None:
                        tokenizer = AutoTokenizer.from_pretrained(
                            MODEL_PATH, trust_remote_code=True, local_files_only=True
                        )
                    document = teacher_sft_document(tokenizer, row, max_tokens=max_document_tokens)
                else:
                    document = frozen_sft_document(row, max_tokens=max_document_tokens)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                excluded.append({"row_index": row_index, "reason": str(exc)})
            else:
                documents.append(document)
    if not documents:
        raise ValueError("No eligible generated SFT documents")
    batches = pack_documents(documents, max_tokens=STEP_TOKENS)
    records = []
    selected_tokens = 0
    selected_loss_tokens = 0
    for batch_index, batch in enumerate(batches):
        if selected_tokens >= token_budget:
            break
        ids = np.array(
            [token for document in batch["documents"] for token in document["input_ids"]],
            dtype=np.int32,
        )
        labels = np.array(
            [label for document in batch["documents"] for label in document["labels"]],
            dtype=np.int64,
        )
        name = f"batch-{batch_index:06d}.npz"
        temporary = output / (name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(handle, input_ids=ids, labels=labels)
        target = output / name
        temporary.replace(target)
        selected_tokens += batch["tokens"]
        selected_loss_tokens += batch["loss_tokens"]
        records.append(
            {
                "file": name,
                "sha256": file_hash(target),
                "lengths": batch["lengths"],
                "tokens": batch["tokens"],
                "loss_tokens": batch["loss_tokens"],
                "document_sha256": [x["text_sha256"] for x in batch["documents"]],
            }
        )
    manifest = {
        "schema": "k2-interp/sft-data/1",
        "run_id": run_id,
        "source": {
            "path": source_path,
            "sha256": file_hash(source),
            "selection": "exact frozen or chat-template-generated token IDs; model-produced tokens only",
            "source_documents": len(documents),
            "source_tokens": sum(len(x["input_ids"]) for x in documents),
            "rejected_records": excluded,
            "generated_tasks_only": True,
            "heldout_leak_gate": "passed for every included record",
            "snorkel_tasks_or_trajectories": False,
            "benchmark_tasks_or_trajectories": False,
        },
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": REVISION,
        "step_token_bound": STEP_TOKENS,
        "max_document_tokens": max_document_tokens,
        "token_budget": token_budget,
        "steps": len(records),
        "tokens": selected_tokens,
        "loss_tokens": selected_loss_tokens,
        "batches": records,
    }
    save_json(output / "manifest.json", manifest)
    data_volume.commit()
    return {key: value for key, value in manifest.items() if key != "batches"}


def read_batch(root: Path, record: dict):
    import numpy as np

    path = root / record["file"]
    if file_hash(path) != record["sha256"]:
        raise ValueError(f"Training batch hash mismatch: {path}")
    arrays = np.load(path)
    lengths = record["lengths"]
    width = max(lengths)
    input_ids = np.full((len(lengths), width), 0, dtype=np.int64)
    labels = np.full((len(lengths), width), -100, dtype=np.int64)
    mask = np.zeros((len(lengths), width), dtype=np.int64)
    offset = 0
    for row, length in enumerate(lengths):
        input_ids[row, :length] = arrays["input_ids"][offset : offset + length]
        labels[row, :length] = arrays["labels"][offset : offset + length]
        mask[row, :length] = 1
        offset += length
    return input_ids, labels, mask


def lr_lambda(total_steps: int, warmup: int):
    def schedule(step: int) -> float:
        if step < warmup:
            return 1e-4 + (1 - 1e-4) * step / max(warmup, 1)
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1.0))) / 2

    return schedule


def save_checkpoint(model, optimizer, scheduler, output: Path, state: dict) -> None:
    checkpoint = output / f"checkpoint-{state['next_batch']:06d}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(checkpoint / "adapter")
    import torch

    torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
    torch.save(scheduler.state_dict(), checkpoint / "scheduler.pt")
    state = {**state, "checkpoint": str(checkpoint)}
    save_json(checkpoint / "trainer_state.json", state)
    save_json(output / "latest.json", state)
    runs.commit()


@app.function(
    image=image,
    gpu="H200:8",
    cpu=16,
    memory=262144,
    timeout=86400,
    max_containers=2,
    retries=0,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
        "/data": data_volume.with_mount_options(read_only=True),
        "/out": runs,
    },
)
def train_attention(config: dict):
    """Train rank-16 attention LoRA with resumable optimizer/data state."""
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    from k2_interp.weights import native_load

    started = time.monotonic()
    run_id = config["run_id"]
    data_root = Path("/data") / config["data_run"]
    manifest = json.loads((data_root / "manifest.json").read_text())
    data_hash = file_hash(data_root / "manifest.json")
    output = Path("/out") / run_id
    output.mkdir(parents=True, exist_ok=True)
    request = {
        **config,
        "checkpoint": CHECKPOINT,
        "checkpoint_revision": REVISION,
        "data_manifest_sha256": data_hash,
        "adapter": "rank-16 attention q/k/v/o; alpha-32; dropout-0",
        "optimizer": "AdamW lr-3e-4 beta-0.9/0.95 wd-0.06 clip-1 cosine warmup-30",
        "snorkel_tasks_or_trajectories": False,
        "benchmark_tasks_or_trajectories": False,
    }
    request_path = output / "request.json"
    request_hash = digest(request)
    if request_path.exists() and json.loads(request_path.read_text())["sha256"] != request_hash:
        raise ValueError("Run id already belongs to another training request")
    save_json(request_path, {"sha256": request_hash, **request})
    model, tokenizer, identity = native_load(CHECKPOINT, "/weights")
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=r"model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        task_type=None,
    )
    model = get_peft_model(model, lora)
    from k2_interp.sft import chunked_head_forward

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=3e-4,
        betas=(0.9, 0.95),
        weight_decay=0.06,
    )
    batch_offset = config.get("batch_offset", 0)
    if not 0 <= batch_offset < manifest["steps"]:
        raise ValueError("batch_offset is outside the prepared data")
    requested_steps = config.get("max_steps") or manifest["steps"] - batch_offset
    max_steps = min(batch_offset + requested_steps, manifest["steps"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(max_steps, warmup=30))
    latest_path = output / "latest.json"
    latest = json.loads(latest_path.read_text()) if latest_path.exists() else None
    if latest and "checkpoint" not in latest:
        raise ValueError("Latest training state is not a resumable checkpoint")
    if latest:
        checkpoint = Path(latest["checkpoint"])
        set_peft_model_state_dict(
            model, load_file(checkpoint / "adapter" / "adapter_model.safetensors")
        )
        optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", weights_only=False))
        scheduler.load_state_dict(torch.load(checkpoint / "scheduler.pt", weights_only=False))
    next_batch = latest["next_batch"] if latest else batch_offset
    tokens_seen = latest["tokens_seen"] if latest else 0
    loss_tokens_seen = latest["loss_tokens_seen"] if latest else 0
    log_path = output / "steps.jsonl"
    while next_batch < max_steps:
        record = manifest["batches"][next_batch]
        ids, labels, mask = read_batch(data_root, record)
        device = model.get_input_embeddings().weight.device
        ids = torch.tensor(ids, device=device)
        labels = torch.tensor(labels, device=device)
        mask = torch.tensor(mask, device=device)
        step_started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        result = chunked_head_forward(
            model,
            input_ids=ids,
            attention_mask=mask,
            labels=labels,
        )
        result.loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        next_batch += 1
        tokens_seen += record["tokens"]
        loss_tokens_seen += record["loss_tokens"]
        seconds = time.monotonic() - step_started
        log = {
            "step": next_batch,
            "loss": float(result.loss.detach()),
            "gradient_norm": float(gradient_norm),
            "lr": scheduler.get_last_lr()[0],
            "seconds": seconds,
            "tokens_per_second": record["tokens"] / seconds,
            "tokens_seen": tokens_seen,
            "loss_tokens_seen": loss_tokens_seen,
            "elapsed_seconds": time.monotonic() - started,
        }
        with log_path.open("a") as handle:
            handle.write(json.dumps(log) + "\n")
        print(json.dumps(log), flush=True)
        state = {
            "run_id": run_id,
            "next_batch": next_batch,
            "max_steps": max_steps,
            "tokens_seen": tokens_seen,
            "loss_tokens_seen": loss_tokens_seen,
            "data_manifest_sha256": data_hash,
        }
        if next_batch % 250 == 0 or next_batch == max_steps:
            save_checkpoint(model, optimizer, scheduler, output, state)
        elif next_batch % 25 == 0:
            save_json(output / "progress.json", state)
            runs.commit()
    final_adapter = output / "final-adapter"
    if not final_adapter.exists():
        shutil.copytree(output / f"checkpoint-{max_steps:06d}" / "adapter", final_adapter)
    result = {
        "status": "complete",
        "run_id": run_id,
        "checkpoint": identity,
        "steps": next_batch,
        "tokens": tokens_seen,
        "loss_tokens": loss_tokens_seen,
        "elapsed_seconds": time.monotonic() - started,
        "final_adapter": str(final_adapter),
        "merged_checkpoint": None,
    }
    save_json(output / "complete.json", result)
    runs.commit()
    return result


@app.function(
    image=image,
    gpu="H200:8",
    cpu=16,
    memory=262144,
    timeout=3600,
    max_containers=2,
    retries=0,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
        "/out": runs,
    },
)
def router_gradient_smoke():
    """Prove the PEFT-aware native router path has real nonzero gradients."""
    import torch
    from peft import LoraConfig, get_peft_model

    from k2_interp.sft import use_differentiable_routers
    from k2_interp.weights import native_load

    model, _, _ = native_load(CHECKPOINT, "/weights")
    ids = torch.arange(512, device=model.get_input_embeddings().weight.device).unsqueeze(0)
    ids %= model.config.vocab_size
    baseline = model(input_ids=ids, use_cache=False).logits
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=r"model\.layers\.\d+\.mlp\.gate",
        task_type=None,
    )
    model = get_peft_model(model, config)
    count = use_differentiable_routers(model)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    with torch.no_grad():
        observed_logits = model(input_ids=ids, use_cache=False).logits
        difference = (observed_logits.float() - baseline.float()).abs()
        with model.disable_adapter():
            disabled_logits = model(input_ids=ids, use_cache=False).logits
        disabled_difference = (disabled_logits.float() - baseline.float()).abs()
    observed = model(input_ids=ids, labels=ids, use_cache=False)
    parity = bool(torch.equal(baseline, observed_logits))
    observed.loss.backward()
    gradients = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if ".mlp.gate." in name and "lora_" in name
    }
    nonzero = sum(
        bool(torch.count_nonzero(gradient))
        for gradient in gradients.values()
        if gradient is not None
    )
    report = {
        "router_layers": count,
        "zero_init_logit_parity": parity,
        "max_abs_logit_difference": float(difference.max()),
        "mean_abs_logit_difference": float(difference.mean()),
        "argmax_agreement": float(
            (observed_logits.argmax(-1) == baseline.argmax(-1)).float().mean()
        ),
        "adapters_disabled_max_abs_logit_difference": float(disabled_difference.max()),
        "adapter_gradient_tensors": len(gradients),
        "nonzero_gradient_tensors": nonzero,
    }
    report["status"] = "parity_review" if not parity else "complete"
    save_json(Path("/out") / "router-gradient-smoke.json", report)
    runs.commit()
    if count != 58 or nonzero == 0:
        raise ValueError(f"Router gradient check failed: {report}")
    return report


@app.function(
    image=image,
    gpu="H200:8",
    cpu=16,
    memory=262144,
    timeout=21600,
    retries=0,
    volumes={
        "/weights": weights.with_mount_options(read_only=True),
        "/legacy": legacy.with_mount_options(read_only=True),
        "/out": runs,
    },
)
def merge_attention(run_id: str):
    """Merge a completed attention adapter into a full standalone checkpoint."""
    from peft import PeftModel

    from k2_interp.weights import native_load

    model, tokenizer, identity = native_load(CHECKPOINT, "/weights")
    output = Path("/out") / run_id
    model = PeftModel.from_pretrained(model, output / "final-adapter")
    model = model.merge_and_unload()
    merged = output / "merged-sft-3-1500"
    model.save_pretrained(merged, safe_serialization=True, max_shard_size="20GB")
    tokenizer.save_pretrained(merged)
    for path in MODEL_PATH.iterdir():
        if path.suffix in (".py", ".jinja"):
            shutil.copy2(path, merged / path.name)
    shards = sorted(merged.glob("*.safetensors"))
    receipt = {
        "status": "complete",
        "base": identity,
        "run_id": run_id,
        "merged_checkpoint": str(merged),
        "weight_shards": len(shards),
        "weight_bytes": sum(path.stat().st_size for path in shards),
        "standalone": True,
    }
    save_json(merged / "merge-receipt.json", receipt)
    runs.commit()
    return receipt
