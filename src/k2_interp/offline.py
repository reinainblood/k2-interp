"""CPU-only cross-checkpoint score and gradient-alignment analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .artifacts import atomic_json


def load_records(paths: list[str | Path]) -> list[dict]:
    records = []
    for path in paths:
        value = json.loads(Path(path).read_text())
        records.extend(value if isinstance(value, list) else [value])
    return records


def loss_buckets(records: list[dict]) -> dict:
    buckets = {}
    for record in records:
        metrics = record["metrics"]
        labels = record.get("sample", {}).get("labels", {})
        key = labels.get("window_role") or labels.get("trigger") or "all"
        bucket = buckets.setdefault(
            key,
            {
                "samples": 0,
                "tokens": 0,
                "logprob_sum": 0.0,
                "entropy_sum": 0.0,
                "gold_rank_sum": 0.0,
            },
        )
        mask = metrics["model_produced_mask"]
        selected = [i for i, keep in enumerate(mask) if keep]
        bucket["samples"] += 1
        bucket["tokens"] += len(selected)
        bucket["logprob_sum"] += sum(metrics["token_logprobs"][i] for i in selected)
        bucket["entropy_sum"] += sum(metrics["token_entropy"][i] for i in selected)
        bucket["gold_rank_sum"] += sum(metrics["gold_rank"][i] for i in selected)
    for bucket in buckets.values():
        n = bucket["tokens"]
        bucket["mean_logprob"] = bucket["logprob_sum"] / n if n else None
        bucket["mean_entropy"] = bucket["entropy_sum"] / n if n else None
        bucket["mean_gold_rank"] = bucket["gold_rank_sum"] / n if n else None
    return buckets


def cross_checkpoint_loss(records: list[dict]) -> list[dict]:
    curves = {}
    for record in records:
        sample_id = record["sample"]["id"]
        curves.setdefault(sample_id, []).append(
            {
                "checkpoint": record["checkpoint"],
                "masked_sum_logprob": record["metrics"]["masked_sum_logprob"],
                "masked_mean_logprob": record["metrics"]["masked_mean_logprob"],
                "masked_tokens": record["metrics"]["masked_tokens"],
            }
        )
    output = []
    for sample_id, points in sorted(curves.items()):
        points.sort(key=lambda p: p["checkpoint"])
        baseline = points[0]["masked_sum_logprob"]
        output.append(
            {
                "sample_id": sample_id,
                "points": points,
                "delta_sum_logprob_from_first": [
                    {"checkpoint": p["checkpoint"], "delta": p["masked_sum_logprob"] - baseline}
                    for p in points
                ],
            }
        )
    return output


def cosine_alignment(records: list[dict]) -> dict:
    pairs = [
        (float(r["gradient_feature"]), float(r["loss_change"]))
        for r in records
        if "gradient_feature" in r and "loss_change" in r
    ]
    if len(pairs) < 2:
        raise ValueError("Cosine alignment needs at least two feature/loss-change pairs")
    left = math.sqrt(sum(x * x for x, _ in pairs))
    right = math.sqrt(sum(y * y for _, y in pairs))
    return {
        "pairs": len(pairs),
        "cosine": sum(x * y for x, y in pairs) / (left * right) if left and right else None,
        "gradient_norm": left,
        "loss_change_norm": right,
    }


def analyze(paths: list[str | Path], output: str | Path) -> dict:
    records = load_records(paths)
    result = {
        "schema": "k2-interp/offline-analysis/1",
        "records": len(records),
        "loss_buckets": loss_buckets(records),
        "cross_checkpoint_loss": cross_checkpoint_loss(records),
    }
    if any("gradient_feature" in r and "loss_change" in r for r in records):
        result["cosine_alignment"] = cosine_alignment(records)
    atomic_json(Path(output), result)
    return result
