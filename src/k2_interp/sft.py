"""SFT data masks and training-safe native router adapters."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def chunked_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    *,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_tokens: int = 1024,
    **kwargs,
) -> torch.Tensor:
    """Transformers' causal LM loss without a full-vocabulary FP32 allocation."""
    del kwargs
    labels = labels.to(logits.device)
    logits = logits[..., :-1, :].contiguous().view(-1, vocab_size)
    labels = labels[..., 1:].contiguous().view(-1)
    num_items = (labels != ignore_index).sum() if num_items_in_batch is None else num_items_in_batch

    def loss_chunk(token_logits, token_labels):
        return (
            F.cross_entropy(
                token_logits.float(),
                token_labels,
                ignore_index=ignore_index,
                reduction="sum",
            )
            / num_items
        )

    losses = []
    for offset in range(0, labels.numel(), chunk_tokens):
        token_logits = logits[offset : offset + chunk_tokens]
        token_labels = labels[offset : offset + chunk_tokens]
        if torch.is_grad_enabled() and token_logits.requires_grad:
            losses.append(checkpoint(loss_chunk, token_logits, token_labels, use_reentrant=False))
        else:
            losses.append(loss_chunk(token_logits, token_labels))
    return torch.stack(losses).sum()


def chunked_head_forward(model, *, input_ids, attention_mask, labels, **kwargs):
    """Run a causal LM head and loss in chunks from full hidden states."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    outputs = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
        **kwargs,
    )
    hidden_states = outputs.last_hidden_state
    labels = labels.to(hidden_states.device)
    hidden_states = hidden_states[..., :-1, :].contiguous()
    labels = labels[..., 1:].contiguous()
    num_items = (labels != -100).sum()
    flat_hidden = hidden_states.view(-1, hidden_states.shape[-1])
    flat_labels = labels.view(-1)
    chunk_tokens = 1024

    def loss_chunk(token_hidden, token_labels):
        token_logits = base.lm_head(token_hidden)
        return (
            F.cross_entropy(token_logits.float(), token_labels, ignore_index=-100, reduction="sum")
            / num_items
        )

    losses = []
    for offset in range(0, flat_labels.numel(), chunk_tokens):
        token_hidden = flat_hidden[offset : offset + chunk_tokens]
        token_labels = flat_labels[offset : offset + chunk_tokens]
        if torch.is_grad_enabled() and token_hidden.requires_grad:
            losses.append(checkpoint(loss_chunk, token_hidden, token_labels, use_reentrant=False))
        else:
            losses.append(loss_chunk(token_hidden, token_labels))
    return SimpleNamespace(loss=torch.stack(losses).sum())


def split_prompt_response(text: str) -> tuple[str, str]:
    """Split only released records with an explicit response boundary."""
    for separator in ("\n\n***\n", "\nA:"):
        if separator in text:
            prefix, response = text.split(separator, 1)
            prefix += separator
            if prefix.strip() and response.strip():
                return prefix, response
    raise ValueError("No unambiguous prompt/response boundary")


def encode_response_only(tokenizer, text: str, *, max_tokens: int = 8192) -> dict[str, Any]:
    """Tokenize a released SFT record and mask everything before its response."""
    prefix, _ = split_prompt_response(text)
    full_ids = tokenizer.encode(text, add_special_tokens=True)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=True)
    if full_ids[: len(prefix_ids)] != prefix_ids:
        raise ValueError("Prompt boundary is not token-aligned")
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None and (not full_ids or full_ids[-1] != eos):
        full_ids.append(eos)
    labels = [-100] * len(prefix_ids) + full_ids[len(prefix_ids) :]
    if len(full_ids) > max_tokens or len(full_ids) == len(prefix_ids):
        raise ValueError("Record is overlong or has no response tokens")
    return {
        "input_ids": full_ids,
        "labels": labels,
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def frozen_sft_document(record: dict, *, max_tokens: int = 32768) -> dict[str, Any]:
    """Validate an exact frozen generated trajectory without retokenizing or truncation."""

    if record.get("schema") != "k2-drift/sft-record/1":
        raise ValueError("Not a generated frozen SFT record")
    provenance = record.get("provenance") or {}
    for screen in (
        "capture_screen",
        "answer_hunting_screen",
        "hidden_verifier",
        "heldout_leak_gate",
    ):
        if provenance.get(screen) != "passed":
            raise ValueError(f"Missing passed provenance screen: {screen}")
    report_hash = provenance.get("heldout_leak_report_sha256", "")
    if len(report_hash) != 64:
        raise ValueError("Missing held-out leak report hash")
    try:
        int(report_hash, 16)
    except ValueError as exc:
        raise ValueError("Invalid held-out leak report hash") from exc

    ids = record.get("input_ids") or []
    mask = record.get("loss_mask") or []
    if not ids or len(ids) != len(mask) or len(ids) != len(record.get("labels") or []):
        raise ValueError("Frozen token, mask, and label lengths differ")
    if len(ids) > max_tokens:
        raise ValueError(
            f"Frozen record has {len(ids)} tokens, above training limit {max_tokens}; "
            "refusing to compact or truncate"
        )
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Frozen token IDs must be nonnegative integers")
    if any(bit not in (0, 1) for bit in mask) or not any(mask):
        raise ValueError("Loss mask must be binary and select model-produced tokens")
    labels = [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
    if labels != record["labels"]:
        raise ValueError("Labels do not implement the model-produced loss mask")
    payload = json.dumps(
        {
            "input_ids": ids,
            "loss_mask": mask,
            "method": record.get("method"),
            "cut_turn": provenance.get("cut_turn"),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    token_hash = hashlib.sha256(payload).hexdigest()
    if token_hash != record.get("token_sha256"):
        raise ValueError("Frozen SFT token hash mismatch")
    return {
        "input_ids": ids,
        "labels": labels,
        "text_sha256": token_hash,
        "task": record.get("task"),
        "trial_name": record.get("trial_name"),
    }


def teacher_sft_document(tokenizer, record: dict, *, max_tokens: int = 32768) -> dict[str, Any]:
    """Render a public-evidence teacher solution with loss on its assistant completion only."""

    messages = record.get("messages") or []
    if len(messages) < 3 or messages[-1].get("role") != "assistant":
        raise ValueError("Teacher record must end with one assistant solution")
    if any(message.get("role") == "assistant" for message in messages[:-1]):
        raise ValueError("Teacher record must contain exactly one assistant turn")
    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        reasoning_effort="high",
    )
    full = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=False,
        reasoning_effort="high",
    )
    if full[: len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Teacher completion is not token-aligned with its prompt")
    mask = [0] * len(prompt) + [1] * (len(full) - len(prompt))
    frozen = {
        "schema": "k2-drift/sft-record/1",
        "trial_name": record.get("trial_name") or f"{record['task']}__teacher",
        "task": record["task"],
        "method": record["method"],
        "source_type": "teacher_full_solution",
        "input_ids": full,
        "loss_mask": mask,
        "labels": [token if keep else -100 for token, keep in zip(full, mask, strict=True)],
        "provenance": record["provenance"],
    }
    payload = json.dumps(
        {
            "input_ids": full,
            "loss_mask": mask,
            "method": frozen["method"],
            "cut_turn": None,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    frozen["token_sha256"] = hashlib.sha256(payload).hexdigest()
    return frozen_sft_document(frozen, max_tokens=max_tokens)


def pack_documents(documents: list[dict], *, max_tokens: int = 32768) -> list[dict]:
    """Length-sort and pack whole documents without cross-document attention."""
    batches = []
    current = []
    current_tokens = 0
    for document in sorted(documents, key=lambda item: len(item["input_ids"])):
        length = len(document["input_ids"])
        padded = max(length, max((len(x["input_ids"]) for x in current), default=0))
        if current and (
            current_tokens + length > max_tokens or padded * (len(current) + 1) > max_tokens
        ):
            batches.append(make_batch(current))
            current, current_tokens = [], 0
        current.append(document)
        current_tokens += length
    if current:
        batches.append(make_batch(current))
    return batches


def make_batch(documents: list[dict]) -> dict:
    return {
        "documents": documents,
        "lengths": [len(x["input_ids"]) for x in documents],
        "tokens": sum(len(x["input_ids"]) for x in documents),
        "loss_tokens": sum(sum(label != -100 for label in x["labels"]) for x in documents),
    }


def router_forward(block, hidden_states: torch.Tensor) -> torch.Tensor:
    """Native K2 MoE forward, except the router goes through its PEFT wrapper.

    Upstream calls ``F.linear(..., block.gate.weight)`` directly, so a LoRA
    wrapper on ``block.gate`` otherwise receives no gradient. At zero adapter
    initialization this is exactly the native computation.
    """
    residuals = hidden_states
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, hidden_dim)
    gate = block.gate
    if hasattr(gate, "lora_A"):
        # Native K2 deliberately excludes bias from sigmoid routing weights;
        # bias is added later only for top-k selection. Preserve that split
        # while applying the active LoRA delta through the PEFT parameters.
        router_logits = F.linear(hidden_states, gate.weight)
        if not gate.disable_adapters and not gate.merged:
            result_dtype = router_logits.dtype
            for active_adapter in gate.active_adapters:
                lora_A = gate.lora_A[active_adapter]
                lora_B = gate.lora_B[active_adapter]
                dropout = gate.lora_dropout[active_adapter]
                x = gate._cast_input_dtype(hidden_states, lora_A.weight.dtype)
                router_logits = (
                    router_logits + lora_B(lora_A(dropout(x))) * gate.scaling[active_adapter]
                )
            router_logits = router_logits.to(result_dtype)
    else:
        router_logits = F.linear(hidden_states, gate.weight)
    if block.router_score_func == "softmax":
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    else:
        assert block.router_score_func == "sigmoid"
        routing_weights = F.sigmoid(router_logits.to(torch.float32))
    routing_weights_for_choice = routing_weights
    if block.gate.bias is not None:
        routing_weights_for_choice = routing_weights + block.gate.bias.to(routing_weights.dtype)
    _, selected_experts = torch.topk(routing_weights_for_choice, block.top_k, dim=-1)
    routing_weights = torch.gather(routing_weights, dim=-1, index=selected_experts)
    if block.norm_topk_prob:
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
    routing_weights = (routing_weights * block.router_scaling_factor).to(hidden_states.dtype)
    final_hidden_states = torch.zeros(
        (batch_size * sequence_length, hidden_dim),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    expert_mask = F.one_hot(selected_experts, num_classes=block.num_experts).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_layer = block.experts[expert_idx]
        idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
        current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
        current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
        final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
    final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
    if block.num_shared_experts > 0:
        final_hidden_states = final_hidden_states + block.shared_experts(residuals)
    return final_hidden_states, router_logits


def use_differentiable_routers(model) -> int:
    """Install the PEFT-aware native forward on every sparse MoE block."""
    import types

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    count = 0
    for layer in base.model.layers:
        block = layer.mlp
        if hasattr(block, "experts"):
            block.forward = types.MethodType(router_forward, block)
            count += 1
    return count
