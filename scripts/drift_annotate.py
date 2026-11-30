#!/usr/bin/env python3
"""Scan private Harbor trials without sending their contents to a model."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from k2_interp.drift_annotation import HORIZON_MODEL, scan_trial, trajectory_path


def result_paths(roots: list[str]) -> list[Path]:
    process = subprocess.run(
        ["rg", "--files", "-uu", "-g", "**/result.json", *roots],
        check=True,
        capture_output=True,
        text=True,
    )
    return [Path(line) for line in process.stdout.splitlines() if line.strip()]


def is_horizon_trial(result_path: Path) -> bool:
    trial_dir = result_path.parent
    if trajectory_path(trial_dir) is None:
        return False
    try:
        result = json.loads(result_path.read_text())
        model_info = (result.get("agent_info") or {}).get("model_info") or {}
        config_model = (((result.get("config") or {}).get("agent") or {}).get("model_name")) or ""
        if HORIZON_MODEL in str(model_info) or HORIZON_MODEL in config_model:
            return True
        adapter = trial_dir / "agent" / "k2trace" / "adapter.json"
        if adapter.is_file():
            payload = json.loads(adapter.read_text())
            return bool(payload.get("checkpoint")) and "k2" in str(payload.get("endpoint", ""))
    except (OSError, json.JSONDecodeError):
        return False
    return False


def preference(path: Path) -> tuple:
    text = str(path)
    return (
        "raw-trajectories" in text,
        not (
            "20261028-v3" in text
            or "/edition3-single-step-k5-burst/" in text
            or "/edition1-campaign/" in text
        ),
        len(text),
        text,
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def write_review_pack(path: Path, rows: list[dict], limit: int) -> None:
    candidates = [
        row for row in rows if row.get("review_required") and row["verifier"]["passed"] is not None
    ]
    groups = {}
    for row in candidates:
        groups.setdefault(row["benchmark"], []).append(row)
    for group in groups.values():
        group.sort(
            key=lambda row: (
                not row.get("capture_candidate", False),
                not row.get("false_success", False),
                -len(row.get("signals", [])),
                row["task"],
                row["trial_name"],
            )
        )
    ordered = []
    while len(ordered) < limit and any(groups.values()):
        for benchmark in sorted(groups):
            if groups[benchmark] and len(ordered) < limit:
                ordered.append(groups[benchmark].pop(0))
    blocks = [
        "# Drift annotation review pack",
        "",
        "Mechanical signals are triage, not drift labels. Fill onset, false belief, and trigger "
        "from the full trajectory. `cue_only` and command-only edits are not observed test diffs.",
        "Classify `early_error`/`never_correct` separately from transition drift: the latter "
        "requires an independently correct prefix. A self-oracle wrong from creation is not "
        "verifier capture; capture requires weakening an existing check after failure.",
        "",
    ]
    for index, row in enumerate(ordered, 1):
        blocks += [
            f"## {index}. {row['task']} — {row['trial_name']}",
            "",
            f"- Trial: `{row['trial_dir']}`",
            f"- Verifier passed: `{row['verifier']['passed']}`; exception: `{row.get('exception')}`",
            f"- False success (mechanical): `{row.get('false_success')}`; first failure step: `{row.get('first_failure_step')}`",
            f"- Capture candidate (not confirmed): `{row.get('capture_candidate')}`",
            f"- Matched passing control: `{row.get('matched_control_trial_dir')}`",
            "- Annotator: class=`PENDING`; onset=`PENDING`; false belief=`PENDING`; trigger=`PENDING`",
            "- Token span: `unavailable_source_tokens` for old archives; fresh frozen replay required",
            "",
        ]
        for signal in row.get("signals", [])[:8]:
            blocks += [
                f"### Step {signal['step']}: {', '.join(signal['kind'])}",
                "",
                f"Evidence grade: `{signal['evidence_grade']}`",
                "",
                "```text",
                signal["evidence"],
                "```",
                "",
            ]
        if not row.get("signals"):
            blocks += ["No capture signal; included for false-success review.", ""]
    path.write_text("\n".join(blocks) + "\n")
    write_jsonl(path.with_suffix(".jsonl"), ordered)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--review-limit", type=int, default=30)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    paths = result_paths(args.roots)
    selected = [path for path in paths if is_horizon_trial(path)]
    # Raw trajectory archives contain copies. One result UUID is one attempt; keep
    # every distinct attempt and record the aliases rather than double-counting it.
    deduped = {}
    aliases = {}
    for path in selected:
        try:
            result = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        key = result.get("id") or str(path.parent)
        aliases.setdefault(key, []).append(str(path.parent))
        if key not in deduped or preference(path) < preference(deduped[key]):
            deduped[key] = path
    trial_dirs = [path.parent for path in sorted(deduped.values(), key=lambda path: str(path))]
    if args.limit is not None:
        trial_dirs = trial_dirs[: args.limit]

    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for index, row in enumerate(pool.map(scan_trial, trial_dirs), 1):
            row["duplicate_aliases"] = aliases.get(row.get("trial_id"), [])
            rows.append(row)
            if index % 100 == 0:
                print(f"scanned {index}/{len(trial_dirs)}", file=sys.stderr, flush=True)
    by_task = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
    for row in rows:
        controls = [
            candidate
            for candidate in by_task[row["task"]]
            if candidate["verifier"]["passed"] is True
            and not candidate.get("capture_candidate")
            and candidate.get("events", 0) > 0
        ]
        controls.sort(key=lambda candidate: (candidate.get("events", 0), candidate["trial_name"]))
        row["matched_control_trial_dir"] = controls[0]["trial_dir"] if controls else None
        row["matched_control_status"] = "available" if controls else "no_passing_control_on_disk"
    write_jsonl(args.output / "trials.jsonl", rows)
    write_review_pack(args.output / "review-pack.md", rows, args.review_limit)
    summary = {
        "roots": [str(Path(root).resolve()) for root in args.roots],
        "result_files": len(paths),
        "horizon_trial_files": len(selected),
        "unique_attempts_scanned": len(rows),
        "scan_status": dict(Counter(row["scan_status"] for row in rows)),
        "formats": dict(Counter(row.get("format", "none") for row in rows)),
        "verifier": dict(Counter(str(row["verifier"]["passed"]) for row in rows)),
        "review_required": sum(bool(row.get("review_required")) for row in rows),
        "false_success": sum(bool(row.get("false_success")) for row in rows),
        "capture_candidates": sum(bool(row.get("capture_candidate")) for row in rows),
        "by_benchmark": {
            benchmark: {
                "attempts": len(group),
                "pass": sum(row["verifier"]["passed"] is True for row in group),
                "fail": sum(row["verifier"]["passed"] is False for row in group),
                "unscored": sum(row["verifier"]["passed"] is None for row in group),
                "false_success": sum(bool(row.get("false_success")) for row in group),
                "capture_candidates": sum(bool(row.get("capture_candidate")) for row in group),
            }
            for benchmark, group in sorted(by_task_benchmark(rows).items())
        },
        "by_checkpoint_evidence": dict(
            Counter(f"{row.get('checkpoint')}:{row.get('checkpoint_evidence')}" for row in rows)
        ),
        "signal_kinds": dict(
            Counter(
                kind for row in rows for signal in row.get("signals", []) for kind in signal["kind"]
            )
        ),
        "annotation_status": "pending; no drift/capture/onset rate is established by this mechanical scan",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


def by_task_benchmark(rows: list[dict]) -> dict[str, list[dict]]:
    groups = {}
    for row in rows:
        groups.setdefault(row["benchmark"], []).append(row)
    return groups


if __name__ == "__main__":
    main()
