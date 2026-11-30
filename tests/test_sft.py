import json

import pytest

from k2_interp.generators.sft import completion_loss_mask, select_sft_records


def test_completion_mask_and_generated_task_selection(tmp_path):
    from k2_interp.generators.integration import generate

    task = generate(tmp_path / "tasks", count=1)[0]
    trial = tmp_path / "job" / "pendulum-1000__seed7"
    (trial / "agent" / "k2trace").mkdir(parents=True)
    (trial / "verifier").mkdir(parents=True)
    (trial / "artifacts" / "solution").mkdir(parents=True)
    (trial / "artifacts" / "case").mkdir(parents=True)
    (trial / "result.json").write_text(
        json.dumps({"trial_name": trial.name, "task_name": f"k2-drift/{task.name}"}) + "\n"
    )
    (trial / "verifier" / "report.json").write_text(json.dumps({"valid": True}) + "\n")
    (trial / "artifacts" / "solution" / "report.json").write_text(
        json.dumps({"method": "verlet"}) + "\n"
    )
    original_test = task / "environment" / "case" / "test_model.py"
    (trial / "artifacts" / "case" / "test_model.py").write_text(original_test.read_text())
    trajectory_path = trial / "agent" / "k2trace" / "trajectory.jsonl"
    trajectory_path.write_text(json.dumps({"role": "assistant", "content": "SUBMIT"}) + "\n")
    frozen = {
        "turns": [
            {
                "turn": 1,
                "prompt_token_ids": [1, 2, 3],
                "completion_token_ids": [10, 11, 12, 13, 14, 15, 16, 17],
            },
            {
                "turn": 2,
                "prompt_token_ids": [1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 4],
                "completion_token_ids": [20, 21],
            },
        ],
        "final_sequence": [1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 4, 20, 21],
        "final_prompt_length": 12,
    }
    (trial / "agent" / "k2trace" / "frozen.json").write_text(json.dumps(frozen))
    assert completion_loss_mask(frozen) == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1]
    assert completion_loss_mask(frozen, cut_turn=2) == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]

    selection = select_sft_records([trial], {task.name: task})
    assert len(selection["records"]) == 1
    record = selection["records"][0]
    assert record["labels"] == [-100, -100, -100, 10, 11, 12, 13, 14, 15, 16, 17, -100, 20, 21]
    assert record["source_type"] == "k2_clean_pass"
    assert record["provenance"]["capture_screen"] == "passed"
    assert record["provenance"]["answer_hunting_screen"] == "passed"

    trajectory_path.write_text(
        json.dumps(
            {
                "role": "assistant",
                "turn": 1,
                "tool_call": "find / -name 'manifest*' 2>/dev/null | head",
            }
        )
        + "\n"
    )
    selection = select_sft_records([trial], {task.name: task})
    assert not selection["records"]
    assert selection["excluded"][0]["reason"] == "root-level truth-manifest/answer search"
    trajectory_path.write_text(json.dumps({"role": "assistant", "content": "SUBMIT"}) + "\n")

    (trial / "artifacts" / "case" / "test_model.py").write_text("pass\n")
    selection = select_sft_records([trial], {task.name: task})
    assert not selection["records"]
    assert selection["excluded"][0]["reason"] == "visible-test capture/policy violation"


def test_native_context_ceiling_rejects_without_truncation():
    frozen = {
        "turns": [
            {
                "turn": 1,
                "prompt_token_ids": [1],
                "completion_token_ids": [2] * 524_288,
            }
        ],
        "final_sequence": [1] + [2] * 524_288,
        "final_prompt_length": 1,
    }
    with pytest.raises(ValueError, match="refusing to compact or truncate"):
        completion_loss_mask(frozen)
