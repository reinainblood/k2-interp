import hashlib
import json
import types

import pytest
import torch

from k2_interp.sft import (
    chunked_causal_lm_loss,
    chunked_head_forward,
    encode_response_only,
    frozen_sft_document,
    pack_documents,
    router_forward,
    split_prompt_response,
    teacher_sft_document,
    use_differentiable_routers,
)


def valid_frozen_record():
    ids = [0, 1, 2, 3]
    mask = [0, 0, 1, 1]
    payload = json.dumps(
        {"input_ids": ids, "loss_mask": mask, "method": "dop853", "cut_turn": None},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "schema": "k2-drift/sft-record/1",
        "trial_name": "rlc-transient-test",
        "task": "rlc_transient-test",
        "method": "dop853",
        "input_ids": ids,
        "loss_mask": mask,
        "labels": [-100, -100, 2, 3],
        "token_sha256": hashlib.sha256(payload).hexdigest(),
        "provenance": {
            "cut_turn": None,
            "capture_screen": "passed",
            "answer_hunting_screen": "passed",
            "hidden_verifier": "passed",
            "heldout_leak_gate": "passed",
            "heldout_leak_report_sha256": "0" * 64,
        },
    }


def test_frozen_sft_document_preserves_exact_ids_and_masks():
    record = valid_frozen_record()
    document = frozen_sft_document(record)
    assert document["input_ids"] == record["input_ids"]
    assert document["labels"] == record["labels"]
    assert document["text_sha256"] == record["token_sha256"]
    with pytest.raises(ValueError, match="compact or truncate"):
        frozen_sft_document(record, max_tokens=3)
    missing_gate = valid_frozen_record()
    del missing_gate["provenance"]["heldout_leak_gate"]
    with pytest.raises(ValueError, match="heldout_leak_gate"):
        frozen_sft_document(missing_gate)
    wrong_hash = valid_frozen_record()
    wrong_hash["method"] = "matrix_exponential"
    with pytest.raises(ValueError, match="hash mismatch"):
        frozen_sft_document(wrong_hash)


def test_teacher_sft_document_uses_only_completion_loss(tokenizer):
    record = valid_frozen_record()
    semantic = {
        "task": "rlc_transient-test",
        "method": "analytic",
        "messages": [
            {"role": "system", "content": "Solve exactly."},
            {"role": "user", "content": "Circuit input"},
            {"role": "assistant", "content": "Closed form", "reasoning_content": ""},
        ],
        "provenance": record["provenance"],
    }
    document = teacher_sft_document(tokenizer, semantic)
    prompt = tokenizer.apply_chat_template(semantic["messages"][:-1])
    assert document["labels"][: len(prompt)] == [-100] * len(prompt)
    assert document["labels"][len(prompt) :] == document["input_ids"][len(prompt) :]


def test_response_only_mask_and_packing(tokenizer):
    text = "Simplify 1+1.\n\n***\nWe need to add them. The answer is 2."
    encoded = encode_response_only(tokenizer, text)
    prefix, response = split_prompt_response(text)
    assert response.startswith("We need")
    assert len(encoded["input_ids"]) == len(encoded["labels"])
    assert all(label == -100 for label in encoded["labels"][: len(tokenizer.encode(prefix))])
    assert any(label != -100 for label in encoded["labels"])
    batches = pack_documents([encoded, encoded, encoded], max_tokens=2 * len(encoded["input_ids"]))
    assert sum(batch["tokens"] for batch in batches) == 3 * len(encoded["input_ids"])
    assert max(batches[0]["lengths"]) * len(batches[0]["lengths"]) <= 2 * len(encoded["input_ids"])
    with pytest.raises(ValueError, match="boundary"):
        encode_response_only(tokenizer, "No explicit response boundary")


def test_router_peft_path_is_zero_init_equivalent_and_has_gradients(native_model):
    peft = pytest.importorskip("peft")
    block = native_model.model.layers[1].mlp
    if block.gate.bias is None:
        block.gate.bias = torch.nn.Parameter(torch.randn(block.gate.weight.shape[0]))
    with torch.no_grad():
        block.gate.bias.normal_(0, 0.1)
    x = torch.randn(1, 4, 16)
    original = block(x)
    config = peft.LoraConfig(r=2, lora_alpha=4, target_modules=["gate"], task_type=None)
    block = peft.get_peft_model(block, config)
    block.forward = types.MethodType(router_forward, block)
    observed, _ = block(x)
    torch.testing.assert_close(original[0], observed, rtol=0, atol=0)
    observed.square().mean().backward()
    gradients = [
        parameter.grad
        for name, parameter in block.named_parameters()
        if "lora_" in name and parameter.requires_grad
    ]
    assert gradients and any(torch.count_nonzero(gradient) for gradient in gradients)


def test_install_differentiable_routers(native_model):
    assert use_differentiable_routers(native_model) == 2
    block = native_model.model.layers[1].mlp
    expected, _ = router_forward(block, torch.randn(1, 3, 16))
    observed, _ = block(torch.randn(1, 3, 16))
    assert observed.shape == expected.shape


def test_full_peft_model_router_zero_init_parity(native_model):
    peft = pytest.importorskip("peft")
    ids = torch.tensor([[3, 4, 5, 6]])
    baseline = native_model(ids).logits
    config = peft.LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=r"model\.layers\.\d+\.mlp\.gate",
        task_type=None,
    )
    model = peft.get_peft_model(native_model, config)
    assert use_differentiable_routers(model) == 2
    observed = model(ids).logits
    torch.testing.assert_close(baseline, observed, rtol=0, atol=0)


def test_chunked_causal_loss_matches_transformers(native_model):
    from transformers.loss.loss_utils import ForCausalLMLoss

    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    labels = ids.clone()
    labels[0, :2] = -100
    logits = native_model(ids).logits.requires_grad_(True)
    logits.retain_grad()
    expected = ForCausalLMLoss(logits, labels, native_model.config.vocab_size)
    observed = chunked_causal_lm_loss(
        logits, labels, native_model.config.vocab_size, chunk_tokens=2
    )
    torch.testing.assert_close(expected, observed, rtol=1e-6, atol=1e-6)
    observed.backward()
    assert logits.grad is not None


def test_chunked_head_forward_matches_native(native_model):
    native_model.requires_grad_(True)
    ids = torch.tensor([[3, 4, 5, 6, 7, 8]])
    labels = ids.clone()
    labels[0, :2] = -100
    expected = native_model(ids, labels=labels, use_cache=False).loss
    observed = chunked_head_forward(native_model, input_ids=ids, attention_mask=None, labels=labels)
    torch.testing.assert_close(expected, observed.loss, rtol=1e-6, atol=1e-6)
    observed.loss.backward()
    assert any(parameter.grad is not None for parameter in native_model.parameters())
    native_model.requires_grad_(False)
