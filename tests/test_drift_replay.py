import json

import pytest
from test_harbor import fake_trial

from k2_interp.drift_replay import build_drift_specs


def test_drift_stage_uses_semantic_onset_and_matched_control(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    turns = [([1, 2, 3], list(range(10, 30))), ([1, 2, 3, 30], list(range(40, 60)))]
    fake_trial(job, "task-test-c1__drift", "science", "test", {"valid": False}, turns)
    fake_trial(job, "task-test-c1__control", "science", "test", {"valid": True}, turns)
    annotations = {
        "windows": [
            {
                "trial_name": "task-test-c1__drift",
                "control_trial_name": "task-test-c1__control",
                "onset_turn": 2,
                "false_belief": "The conserved quantity increases.",
                "trigger": "long numeric output",
            }
        ]
    }
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(annotations))
    spec = build_drift_specs(
        job,
        path,
        checkpoints=["sft_3_1500"],
        run_prefix="study",
        window=8,
        layers=[30],
    )[0]
    assert spec.protocol["stage"] == "drift"
    assert [s.labels["window_role"] for s in spec.samples] == ["drift", "control"]
    assert all(s.labels["onset_turn"] == 2 for s in spec.samples)
    assert spec.capture.layers == [30]
    assert spec.capture.router
    assert spec.protocol["windows"]["task-test-c1__drift"] == [0, 7]
    assert max(spec.capture.positions) < 60

    annotations["windows"][0]["control_trial_name"] = "missing"
    path.write_text(json.dumps(annotations))
    with pytest.raises(KeyError):
        build_drift_specs(job, path, checkpoints=["sft_3_1500"], run_prefix="bad")
