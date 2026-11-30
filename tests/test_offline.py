import json

import pytest

from k2_interp.offline import analyze, cosine_alignment


def score(checkpoint, sample_id, role, logprobs, mask=None):
    mask = mask or [True] * len(logprobs)
    selected = [x for x, keep in zip(logprobs, mask, strict=True) if keep]
    return {
        "checkpoint": checkpoint,
        "sample": {"id": sample_id, "labels": {"window_role": role}},
        "metrics": {
            "token_logprobs": logprobs,
            "token_entropy": [1.0] * len(logprobs),
            "gold_rank": [1] * len(logprobs),
            "model_produced_mask": mask,
            "masked_sum_logprob": sum(selected),
            "masked_mean_logprob": sum(selected) / len(selected),
            "masked_tokens": len(selected),
        },
    }


def test_offline_loss_buckets_alignment_and_checkpoint_curves(tmp_path):
    records = [
        score("sft_3_1500", "a", "drift", [-1.0, -2.0], [True, False]),
        score("trained", "a", "drift", [-0.5, -2.0], [True, False]),
    ]
    paths = []
    for i, record in enumerate(records):
        path = tmp_path / f"score-{i}.json"
        path.write_text(json.dumps(record))
        paths.append(path)
    result = analyze(paths, tmp_path / "analysis.json")
    assert result["loss_buckets"]["drift"]["mean_logprob"] == -0.75
    curve = result["cross_checkpoint_loss"][0]
    assert curve["delta_sum_logprob_from_first"][1]["delta"] == 0.5
    assert (tmp_path / "analysis.json").exists()

    aligned = cosine_alignment(
        [
            {"gradient_feature": 1.0, "loss_change": 2.0},
            {"gradient_feature": 2.0, "loss_change": 4.0},
        ]
    )
    assert aligned["cosine"] == pytest.approx(1.0)
