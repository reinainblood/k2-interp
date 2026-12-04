import json
import struct

import pytest

from k2_interp.registry import CHECKPOINTS
from k2_interp.weights import plan_placement, ready_merged


def test_full_k2_geometry_is_balanced_without_loading_weights(tmp_path):
    # Real-dimensional headers, no 758GB payload: placement reads only metadata.
    tensors = {
        "model.embed_tokens.weight": {"dtype": "BF16", "shape": [250624, 6144]},
        "lm_head.weight": {"dtype": "BF16", "shape": [250624, 6144]},
        "model.norm.weight": {"dtype": "BF16", "shape": [6144]},
    }
    for layer in range(61):
        if layer < 3:
            tensors[f"model.layers.{layer}.mlp.weight"] = {
                "dtype": "BF16",
                "shape": [3, 6144, 16384],
            }
        else:
            tensors[f"model.layers.{layer}.mlp.weight"] = {
                "dtype": "BF16",
                "shape": [193, 3, 6144, 1792],
            }
        tensors[f"model.layers.{layer}.attention.weight"] = {
            "dtype": "BF16",
            "shape": [6144, 6144 * 2 + 1024 * 2],
        }
    header = json.dumps(tensors).encode()
    (tmp_path / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 61}))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "weights.safetensors" for k in tensors}})
    )
    mapping, bytes_per_gpu = plan_placement(tmp_path, {i: 128_000_000_000 for i in range(8)})
    assert set(mapping.values()) == set(range(8))
    assert max(bytes_per_gpu.values()) / min(bytes_per_gpu.values()) < 1.25
    assert max(bytes_per_gpu.values()) < 110_000_000_000
    with pytest.raises(MemoryError):
        plan_placement(tmp_path, {i: 70_000_000_000 for i in range(8)})


def write_merged_receipt(tmp_path, *, revision=None, weight_bytes=7):
    receipt = {
        "status": "complete",
        "run_id": "a2-test-arm",
        "base": {
            "checkpoint": "sft_3_1500",
            "revision": revision or CHECKPOINTS["sft_3_1500"],
            "weight_manifest_sha256": "base-weight-manifest",
        },
        "weight_shards": 1,
        "weight_bytes": weight_bytes,
    }
    (tmp_path / "merge-receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 61}))


def test_merged_arm_preserves_base_identity_and_receipt(tmp_path):
    write_merged_receipt(tmp_path)

    path, lock = ready_merged(tmp_path)

    assert path == tmp_path
    assert lock["revision"] == CHECKPOINTS["sft_3_1500"]
    assert lock["weight_manifest_sha256"] == "base-weight-manifest"
    assert lock["merged_run_id"] == "a2-test-arm"
    assert len(lock["merged_receipt_sha256"]) == 64
    assert lock["local_files"]["config.json"]


def test_merged_arm_rejects_wrong_base_or_incomplete_weights(tmp_path):
    write_merged_receipt(tmp_path, revision="not-the-pinned-base")
    with pytest.raises(ValueError, match="immutable base"):
        ready_merged(tmp_path)

    write_merged_receipt(tmp_path, weight_bytes=8)
    with pytest.raises(ValueError, match="byte count"):
        ready_merged(tmp_path)
