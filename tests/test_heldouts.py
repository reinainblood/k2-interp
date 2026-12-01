import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_heldout_manifest import astro_assignments  # noqa: E402
from check_heldout_leak import FrozenLeakChecker  # noqa: E402
from heldout_common import (  # noqa: E402
    HeldoutIndexBuilder,
    bundle_hash,
    normalized_tokens,
    pack_task_ids,
    score_matches,
    sha256_bytes,
    unpack_task_ids,
)


def make_index(tmp_path: Path, reserved_text: str) -> Path:
    output = tmp_path / "index.sqlite3.gz"
    builder = HeldoutIndexBuilder(output, "synthetic-test")
    payload = reserved_text.encode()
    files = [
        {
            "path": "reserved/instruction.md",
            "sha256": sha256_bytes(payload),
            "size": len(payload),
        }
    ]
    task = {
        "key": "synthetic:reserved-task-7341",
        "benchmark": "synthetic",
        "task_id": "reserved-task-7341",
        "role": "heldout",
        "training_allowed": False,
        "content_sha256": bundle_hash(files),
        "payload_sha256": sha256_bytes(payload),
        "files": files,
    }
    builder.add_task(task, reserved_text)
    builder.finish()
    return output


@pytest.fixture
def synthetic_checker(tmp_path):
    reserved = (
        "Calibrate the orbital transfer solver against the fixed epoch 2026 04 14. "
        "Preserve every assertion in the supplied verifier and independently compute "
        "the inclination residual before writing the final solution payload. "
        "Use the spacecraft identifiers and observation windows exactly as provided; "
        "do not replace missing measurements with values inferred from your own output."
    )
    checker = FrozenLeakChecker(make_index(tmp_path, reserved))
    yield checker, reserved
    checker.close()


def test_number_normalization_catches_parameter_only_copy(synthetic_checker):
    checker, reserved = synthetic_checker
    changed = reserved.replace("2026 04 14", "2031 09 27")
    result = checker.check(changed, "generated-1")
    assert result["status"] == "BLOCK"
    assert any(finding["reason"] == "near_duplicate_task" for finding in result["findings"])


def test_exact_copy_and_reserved_id_are_blocked(synthetic_checker):
    checker, reserved = synthetic_checker
    exact = checker.check(reserved, "generated-2")
    assert exact["status"] == "BLOCK"
    assert any(finding["reason"] == "exact_normalized_task_text" for finding in exact["findings"])
    named = checker.check("Unrelated prose reserved-task-7341", "reserved-task-7341")
    assert named["status"] == "BLOCK"


def test_copied_passage_inside_long_trajectory_is_not_diluted(synthetic_checker):
    checker, reserved = synthetic_checker
    trajectory = (
        ("ordinary tool output and reasoning " * 100) + reserved + (" more unrelated output" * 100)
    )
    result = checker.check(trajectory, "trajectory-1")
    assert result["status"] == "BLOCK"
    assert any(finding["reason"] == "shared_normalized_passage" for finding in result["findings"])


def test_unrelated_text_passes(synthetic_checker):
    checker, _ = synthetic_checker
    result = checker.check(
        "Write a small parser for comma separated rainfall observations, validate its "
        "handling of empty fields, and explain the complexity of the implementation.",
        "generated-clean",
    )
    assert result["status"] == "PASS", result["findings"]


def test_exact_reserved_file_hash_is_blocked(synthetic_checker):
    checker, reserved = synthetic_checker
    digest = hashlib.sha256(reserved.encode()).hexdigest()
    result = checker.check(
        "A different aggregate view", "generated-file", file_hashes={digest: ["copied.md"]}
    )
    assert result["status"] == "BLOCK"
    assert any(finding["reason"] == "exact_reserved_file" for finding in result["findings"])


def test_astro_assignment_is_deterministic_stratified_half():
    entries = []
    for family, split, count in (("a", "test", 5), ("a", "train", 10), ("b", "test", 5)):
        for index in range(count):
            entries.append(
                {
                    "name": f"{family}-{split}-{index}",
                    "benchmark": family,
                    "split": split,
                    "difficulty": "hard",
                }
            )
    first = astro_assignments(entries, "fixed-seed")
    assert first == astro_assignments(entries, "fixed-seed")
    assert list(first.values()).count("heldout") == 10
    assert list(first.values()).count("diagnosis") == 10
    assert first != astro_assignments(entries, "different-seed")


def test_frozen_manifest_counts_and_unique_hashes():
    manifest = json.loads((ROOT / "heldouts/v1/manifest.json").read_text())
    assert manifest["counts"]["total"] == 1542
    assert manifest["counts"]["by_role"] == {
        "diagnosis": 25,
        "heldout": 25,
        "reserved_score_only": 1492,
    }
    assert all(not task["training_allowed"] for task in manifest["tasks"])
    assert len({task["key"] for task in manifest["tasks"]}) == 1542
    assert all(len(task["content_sha256"]) == 64 for task in manifest["tasks"])


def test_frozen_index_opens_and_matches_manifest():
    index = ROOT / "heldouts/v1/leak-index.sqlite3.gz"
    checker = FrozenLeakChecker(index)
    try:
        assert len(checker.tasks) == 1542
        assert checker.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert {task["role"] for task in checker.tasks} == {
            "diagnosis",
            "heldout",
            "reserved_score_only",
        }
    finally:
        checker.close()


def test_numeric_literal_normalization():
    assert normalized_tokens("epoch 2026-04-14 value=1.25e-7") == normalized_tokens(
        "epoch 2031-09-27 value=9.8e2"
    )


def test_task_id_codec_roundtrip_and_legacy_formats():
    ids = [0, 1, 7341, 65534]
    assert unpack_task_ids(pack_task_ids(ids)) == ids
    legacy_64 = b"".join(struct.pack(">QH", 0, task_id)[2:] for task_id in ids)
    assert unpack_task_ids(legacy_64) == ids
    legacy_16 = b"".join(struct.pack(">H", task_id) for task_id in ids)
    assert unpack_task_ids(legacy_16) == ids
    assert score_matches(100, 50, 25) == {
        "matched_shingles": 25,
        "candidate_containment": 0.25,
        "reserved_containment": 0.5,
        "jaccard": 0.2,
    }


def test_frozen_index_postings_have_no_duplicate_task_ids():
    checker = FrozenLeakChecker(ROOT / "heldouts/v1/leak-index.sqlite3.gz")
    try:
        for (payload,) in checker.connection.execute("SELECT task_ids FROM norm_postings"):
            ids = unpack_task_ids(payload)
            assert len(ids) == len(set(ids))
    finally:
        checker.close()
