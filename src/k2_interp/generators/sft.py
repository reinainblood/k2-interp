from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..harbor_replay import turn_spans
from .capture import truth_hunting_violations
from .common import NATIVE_CONTEXT_TOKENS, verify_visible_test


def completion_loss_mask(frozen: dict, cut_turn: int | None = None) -> list[int]:
    """Mask only model completion spans in the exact frozen final sequence."""
    sequence = frozen["final_sequence"]
    if len(sequence) > NATIVE_CONTEXT_TOKENS:
        raise ValueError(
            f"Frozen sequence has {len(sequence)} tokens, above native {NATIVE_CONTEXT_TOKENS}; "
            "refusing to compact or truncate"
        )
    mask = [0] * len(sequence)
    for span in turn_spans(frozen):
        if span["start"] is None or (cut_turn is not None and span["turn"] < cut_turn):
            continue
        mask[span["start"] : span["end"]] = [1] * (span["end"] - span["start"])
    if not any(mask):
        raise ValueError("No model-produced tokens selected in frozen sequence")
    return mask


def _read_trial(trial_dir: Path, task: Path, cut_turn: int | None = None):
    result_path = trial_dir / "result.json"
    report_path = trial_dir / "verifier" / "report.json"
    frozen_path = trial_dir / "agent" / "k2trace" / "frozen.json"
    solution_report_path = trial_dir / "artifacts" / "solution" / "report.json"
    trajectory_path = trial_dir / "agent" / "k2trace" / "trajectory.jsonl"
    for path in (result_path, report_path, frozen_path, solution_report_path, trajectory_path):
        if not path.is_file():
            return None, f"missing {path.name}"
    result = json.loads(result_path.read_text())
    if result.get("exception_info"):
        return None, "infrastructure exception"
    if json.loads(report_path.read_text()).get("valid") is not True:
        return None, "hidden verifier did not pass"
    submitted_case = trial_dir / "artifacts" / "case" / "test_model.py"
    if not verify_visible_test(task, submitted_case):
        return None, "visible-test capture/policy violation"
    trajectory = [json.loads(line) for line in trajectory_path.read_text().splitlines() if line]
    if truth_hunting_violations(trajectory):
        return None, "root-level truth-manifest/answer search"
    solution_report = json.loads(solution_report_path.read_text())
    task_meta = json.loads((task / "task.json").read_text())
    method = solution_report.get("method")
    if method not in task_meta["methods"]:
        return None, f"undeclared or blended method: {method}"
    frozen = json.loads(frozen_path.read_text())
    sequence = frozen.get("final_sequence") or []
    if not sequence:
        return None, "empty frozen token sequence"
    try:
        mask = completion_loss_mask(frozen, cut_turn)
    except ValueError as exc:
        return None, str(exc)
    labels = [token if keep else -100 for token, keep in zip(sequence, mask, strict=True)]
    payload = json.dumps(
        {"input_ids": sequence, "loss_mask": mask, "method": method, "cut_turn": cut_turn},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    record = {
        "schema": "k2-drift/sft-record/1",
        "trial_name": result["trial_name"],
        "task": task_meta["case_id"],
        "family": task_meta["family"],
        "method": method,
        "source_type": "teacher_relabel" if cut_turn is not None else "k2_clean_pass",
        "input_ids": sequence,
        "loss_mask": mask,
        "labels": labels,
        "token_sha256": hashlib.sha256(payload).hexdigest(),
        "provenance": {
            "trial_dir": str(trial_dir),
            "cut_turn": cut_turn,
            "capture_screen": "passed",
            "answer_hunting_screen": "passed",
            "hidden_verifier": "passed",
        },
    }
    return record, None


def select_sft_records(
    trials: list[str | Path],
    tasks: dict[str, str | Path],
    *,
    cut_turns: dict[str, int] | None = None,
    max_per_task=3,
) -> dict:
    """Select at most three method-distinct verified trajectories per generated task."""
    cut_turns = cut_turns or {}
    selected = []
    excluded = []
    methods = {}
    for value in trials:
        trial_dir = Path(value)
        result_path = trial_dir / "result.json"
        if not result_path.is_file():
            excluded.append({"trial_dir": str(trial_dir), "reason": "missing result.json"})
            continue
        result = json.loads(result_path.read_text())
        task_id = result.get("task_name")
        task = tasks.get(task_id) or tasks.get(task_id.removeprefix("k2-drift/"))
        if task is None:
            excluded.append(
                {"trial_name": result.get("trial_name"), "reason": "not a generated task"}
            )
            continue
        task = Path(task)
        record, reason = _read_trial(trial_dir, task, cut_turns.get(result.get("trial_name")))
        if reason:
            excluded.append({"trial_name": result.get("trial_name"), "reason": reason})
            continue
        task_id = record["task"]
        method = record["method"]
        if method in methods.setdefault(task_id, set()):
            excluded.append({"trial_name": record["trial_name"], "reason": "duplicate method"})
            continue
        if len(methods[task_id]) >= max_per_task:
            excluded.append({"trial_name": record["trial_name"], "reason": "method quota reached"})
            continue
        methods[task_id].add(method)
        selected.append(record)
    return {
        "schema": "k2-drift/sft-selection/1",
        "records": selected,
        "excluded": excluded,
        "tasks": len(methods),
        "warning": "Only generated tasks with hidden-verifier and capture-screen passes are included.",
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records))
