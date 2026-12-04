import json

import pytest

from k2_interp.modal_vllm import CHECKPOINT, REVISION, VLLM_URL, validate_merged_checkpoint


def test_transport_identity_matches_serving_checkpoint():
    assert CHECKPOINT == "sft_3_1500"
    assert REVISION == "cfd157f11804b290c47521311874fa24870c5b1e"
    assert VLLM_URL.endswith("k2-interp-vllm-sft-3-1500-serve.us-east.modal.run")


def merged_receipt(revision="base-revision", weight_bytes=7):
    return {
        "status": "complete",
        "base": {
            "revision": revision,
            "weight_manifest_sha256": "base-weight-manifest",
        },
        "weight_shards": 1,
        "weight_bytes": weight_bytes,
    }


def write_merged_checkpoint(tmp_path, receipt):
    (tmp_path / "merge-receipt.json").write_text(json.dumps(receipt))
    (tmp_path / "model-00001-of-00001.safetensors").write_bytes(b"weights")


def test_merged_checkpoint_identity_comes_from_merge_receipt(tmp_path):
    write_merged_checkpoint(tmp_path, merged_receipt())

    receipt = validate_merged_checkpoint(tmp_path, "base-revision")

    assert receipt["base"]["weight_manifest_sha256"] == "base-weight-manifest"


def test_merged_checkpoint_rejects_wrong_base_revision(tmp_path):
    write_merged_checkpoint(tmp_path, merged_receipt())

    with pytest.raises(ValueError, match="base revision"):
        validate_merged_checkpoint(tmp_path, "another-revision")


@pytest.mark.parametrize(
    "receipt, message",
    [
        (merged_receipt(weight_bytes=8), "byte count"),
        ({**merged_receipt(), "weight_shards": 2}, "shard count"),
    ],
)
def test_merged_checkpoint_rejects_incomplete_weights(tmp_path, receipt, message):
    write_merged_checkpoint(tmp_path, receipt)

    with pytest.raises(ValueError, match=message):
        validate_merged_checkpoint(tmp_path, "base-revision")
