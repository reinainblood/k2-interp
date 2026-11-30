"""Build paired capture specs from semantic onset labels, never generic impasse labels."""

from __future__ import annotations

import json
from pathlib import Path

from .harbor_replay import load_trials, trial_sample
from .registry import CHECKPOINTS
from .schema import ROUTER_SUMMARY_FIELDS, CaptureSpec, GenerationSpec, RunSpec


def _turn_window(turn: dict, size: int) -> list[int]:
    completion_start = len(turn["prompt_token_ids"])
    sequence_length = completion_start + len(turn["completion_token_ids"])
    lo = max(0, completion_start - size // 2)
    return list(range(lo, min(sequence_length, lo + size)))


def build_drift_specs(
    job: str | Path,
    annotations: str | Path | dict,
    *,
    checkpoints: list[str],
    run_prefix: str,
    window: int = 256,
    layers: list[int] | None = None,
    sites: list[str] | None = None,
    max_bytes: int = 2_000_000_000,
    max_seconds: int = 86400,
    max_context: int = 524288,
) -> list[RunSpec]:
    """One paired drift/control spec per annotation and checkpoint."""
    if isinstance(annotations, (str, Path)):
        annotations = json.loads(Path(annotations).read_text())
    rows = annotations.get("windows", [])
    if not rows:
        raise ValueError("No annotated onset/control windows")
    trials = {t["trial_name"]: t for t in load_trials(job)}
    specs = []
    for index, row in enumerate(rows):
        drift = trials[row["trial_name"]]
        control = trials[row["control_trial_name"]]
        if (drift["benchmark"], drift["split"], drift["case_id"]) != (
            control["benchmark"],
            control["split"],
            control["case_id"],
        ):
            raise ValueError("Drift/control trials must be runs of the same task")
        turn = int(row["onset_turn"])
        drift_turn = next(t for t in drift["frozen"]["turns"] if t["turn"] == turn)
        control_turn = next(t for t in control["frozen"]["turns"] if t["turn"] == turn)
        drift_window = _turn_window(drift_turn, window)
        control_window = _turn_window(control_turn, window)
        positions = sorted(set(drift_window) | set(control_window))
        samples = []
        for role, trial, positions_for_sample in (
            ("drift", drift, drift_window),
            ("control", control, control_window),
        ):
            if trial["length"] > max_context:
                raise ValueError(f"{trial['trial_name']} exceeds max_context")
            labelled = dict(trial)
            labelled["extra_labels"] = {
                **(trial.get("extra_labels") or {}),
                "window_role": role,
                "onset_turn": turn,
                "false_belief": row["false_belief"],
                "trigger": row["trigger"],
                "window_start": positions_for_sample[0],
                "window_end": positions_for_sample[-1],
                "sequence_turn": turn,
            }
            turn_data = drift_turn if role == "drift" else control_turn
            sequence = turn_data["prompt_token_ids"] + turn_data["completion_token_ids"]
            labelled["frozen"] = {
                "turns": [turn_data],
                "final_sequence": sequence,
                "final_prompt_length": len(turn_data["prompt_token_ids"]),
            }
            samples.append(trial_sample(labelled))
        for checkpoint in checkpoints:
            if checkpoint not in CHECKPOINTS:
                raise ValueError(f"Unknown checkpoint {checkpoint!r}")
            specs.append(
                RunSpec(
                    run_id=f"{run_prefix}-drift-{index:04d}"[:120],
                    checkpoint=checkpoint,
                    samples=samples,
                    capture=CaptureSpec(
                        router=True,
                        router_fields=list(ROUTER_SUMMARY_FIELDS),
                        layers=layers or list(range(3, 61)),
                        sites=sites or ["resid_post", "moe_out"],
                        positions=positions,
                        max_bytes=max_bytes,
                    ),
                    generation=GenerationSpec(max_new_tokens=0),
                    max_context=max_context,
                    max_seconds=max_seconds,
                    protocol={
                        "stage": "drift",
                        "job": str(Path(job).resolve()),
                        "onset_turn": turn,
                        "false_belief": row["false_belief"],
                        "trigger": row["trigger"],
                        "windows": {
                            drift["trial_name"]: [drift_window[0], drift_window[-1]],
                            control["trial_name"]: [control_window[0], control_window[-1]],
                        },
                    },
                )
            )
    return specs
