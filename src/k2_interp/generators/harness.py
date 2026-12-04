from __future__ import annotations

from pathlib import Path

from .common import run_gate


def gate_task(task: str | Path) -> dict:
    return run_gate(Path(task))
