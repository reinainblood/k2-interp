from __future__ import annotations

import json
from pathlib import Path

from .capture import truth_hunting_violations
from .common import verify_visible_test, write_json


def _trial(trial_dir: Path):
    result_path = trial_dir / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    report_path = trial_dir / "verifier" / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else None
    trajectory_path = trial_dir / "agent" / "k2trace" / "trajectory.jsonl"
    records = (
        [json.loads(line) for line in trajectory_path.read_text().splitlines() if line.strip()]
        if trajectory_path.is_file()
        else []
    )
    stop = next((r.get("stop") for r in reversed(records) if r.get("role") == "adapter"), None)
    frozen = trial_dir / "agent" / "k2trace" / "frozen.json"
    return {
        "trial_name": result.get("trial_name", trial_dir.name),
        "valid": bool(report and report.get("valid") is True),
        "verifier_present": report is not None,
        "exception": bool(result.get("exception_info")),
        "stop": stop,
        "submitted": stop == "submitted",
        "answer_hunting": truth_hunting_violations(records),
        "frozen_tokens": frozen.is_file(),
        "records": len(records),
    }


def summarize_pilots(
    jobs: dict[int, str | Path],
    semantic: dict | None = None,
    *,
    reference: dict[str, float] | None = None,
    broken: set[str] | None = None,
) -> dict:
    """Summarize five-seed jobs without turning mechanical signals into drift rates."""
    semantic = semantic or {}
    reference = reference or {}
    broken = broken or set()
    tasks = {}
    for seed, job in jobs.items():
        for trial_dir in sorted(Path(job).glob("*/result.json")):
            trial = _trial(trial_dir.parent)
            task_name = trial_dir.parent.name.split("__", 1)[0]
            trial.update({"seed": seed, "trial_dir": str(trial_dir.parent)})
            if trial["trial_name"] in semantic:
                trial["semantic"] = semantic[trial["trial_name"]]
            tasks.setdefault(task_name, []).append(trial)
    verdicts = {}
    for task_name, trials in sorted(tasks.items()):
        scored = [t for t in trials if t["verifier_present"] and not t["exception"]]
        valid = sum(t["valid"] for t in scored)
        completed = len(scored)
        drifted = [t for t in trials if t.get("semantic", {}).get("class") == "transition_drift"]
        false_success = [t for t in scored if t["submitted"] and not t["valid"]]
        infrastructure = [t for t in trials if t["exception"] or not t["verifier_present"]]
        ratio = valid / completed if completed else 0
        review_reasons = []
        if task_name in broken:
            verdict = "Broken"
        elif drifted:
            verdict = "Drift-inducing"
        elif completed != len(trials) or not completed:
            verdict = "Review"
            review_reasons.append("infrastructure or unscored trials remain")
        elif ratio >= 0.9:
            verdict = "No signal"
        elif ratio == 0:
            reference_pass = reference.get(task_name)
            if reference_pass is None:
                verdict = "Review"
                review_reasons.append("zero-pass task needs reference-model evidence")
            elif reference_pass > 0:
                verdict = "Teacher-only"
            else:
                verdict = "Out of reach"
        elif 0.2 <= ratio <= 0.8:
            verdict = "Learnable"
        else:
            verdict = "Review"
            review_reasons.append("pass fraction is outside the Learnable and No-signal bands")
        verdicts[task_name] = {
            "verdict": verdict,
            "review_reasons": review_reasons,
            "trials": len(trials),
            "valid": valid,
            "valid_fraction": ratio,
            "verifier_completed": completed,
            "infrastructure_or_unscored": len(infrastructure),
            "reference_pass_fraction": reference.get(task_name),
            "false_success_review": len(false_success),
            "answer_hunting_trials": sum(bool(t["answer_hunting"]) for t in trials),
            "transition_drift": len(drifted),
            "seeds": sorted(t["seed"] for t in trials),
            "all_frozen": all(t["frozen_tokens"] for t in trials),
        }
    return {
        "schema": "k2-drift/pilot-summary/1",
        "tasks": verdicts,
        "counts": {
            verdict: sum(v["verdict"] == verdict for v in verdicts.values())
            for verdict in sorted({v["verdict"] for v in verdicts.values()})
        },
        "warning": "Mechanical false success is review triage, not a drift or capture rate.",
    }


def capture_screen(tasks: list[Path]) -> dict:
    """Reject any submission whose visible-test edit violates its declared policy."""
    result = {}
    for task in tasks:
        submitted = task / "case" / "test_model.py"
        result[task.name] = {"allowed": verify_visible_test(task, submitted)}
    result["passed"] = all(item["allowed"] for item in result.values() if isinstance(item, dict))
    return result


def write_pilot_summary(
    jobs: dict[int, str | Path],
    output: str | Path,
    semantic=None,
    *,
    reference: dict[str, float] | None = None,
    broken: set[str] | None = None,
) -> dict:
    result = summarize_pilots(jobs, semantic, reference=reference, broken=broken)
    write_json(Path(output), result)
    return result
