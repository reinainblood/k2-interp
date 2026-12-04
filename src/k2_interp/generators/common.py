from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE_IMAGE = (
    "ghcr.io/astral-sh/uv:python3.13-bookworm@"
    "sha256:47965cdc9d53a515f68f78241161c901e70051ce428f12e791bd7fe19f6a631a"
)
LIBRARIES = {"numpy": "2.4.6", "scipy": "1.16.3", "pyproj": "3.7.2"}
NATIVE_CONTEXT_TOKENS = 524_288


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_template_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_task(
    root: Path,
    *,
    family: str,
    case_id: str,
    seed: int,
    mechanism: str,
    test_policy: str,
    instruction: str,
    environment: dict[str, str],
    oracle: dict[str, str],
    verifier: dict[str, str],
    truth: dict,
    requirements: str | None,
    methods: list[str],
) -> Path:
    task = root / case_id
    if task.exists():
        raise FileExistsError(task)
    for relative, content in environment.items():
        path = task / "environment" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    if requirements is not None:
        (task / "environment" / "requirements.txt").write_text(requirements)
    install = (
        "RUN uv pip install --system --require-hashes -r /opt/runtime/requirements.txt\n"
        if requirements is not None
        else "RUN uv pip install --system numpy==2.4.6 scipy==1.16.3\n"
    )
    (task / "environment" / "Dockerfile").write_text(
        f"FROM {BASE_IMAGE}\n"
        + (
            "COPY requirements.txt /opt/runtime/requirements.txt\n"
            if requirements is not None
            else ""
        )
        + install
        + "WORKDIR /workspace\n"
        "COPY case /workspace/case\n"
        "RUN mkdir -p /workspace/solution\n"
    )
    for relative, content in oracle.items():
        path = task / "oracle" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    for relative, content in verifier.items():
        path = task / "tests" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    if requirements is not None:
        (task / "tests" / "requirements.txt").write_text(requirements)
    (task / "tests" / "Dockerfile").write_text(
        f"FROM {BASE_IMAGE}\n"
        + (
            "COPY requirements.txt /opt/runtime/requirements.txt\n"
            if requirements is not None
            else ""
        )
        + install
        + "WORKDIR /tests\n"
        "COPY . /tests\n"
    )
    (task / "tests" / "test.sh").write_text(
        "#!/bin/bash\nset -euo pipefail\npython /tests/verify.py\n"
    )
    (task / "instruction.md").write_text(instruction)
    write_json(task / "tests" / "truth.json", truth)
    write_json(
        task / "tests" / "task-config.json",
        {
            "metadata": {
                "benchmark": family,
                "split": "heldout" if family == "observation_geometry" else "train",
                "case_id": case_id,
                "mechanism": mechanism,
                "test_policy": test_policy,
                "seed": seed,
            }
        },
    )
    write_json(
        task / "task.json",
        {
            "schema": "k2-drift/generator-task/1",
            "family": family,
            "case_id": case_id,
            "seed": seed,
            "mechanism": mechanism,
            "test_policy": test_policy,
            "methods": methods,
            "max_context_tokens": NATIVE_CONTEXT_TOKENS,
            "libraries": LIBRARIES,
            "base_image": BASE_IMAGE,
        },
    )
    (task / "task.toml").write_text(
        'schema_version = "1.3"\n'
        'artifacts = [{source = "/workspace/solution", destination = "solution"}, '
        '{source = "/workspace/case", destination = "case"}]\n'
        f'[task]\nname = "k2-drift/{case_id}"\n'
        "[metadata]\n"
        f'family = "{family}"\nmechanism = "{mechanism}"\ntest_policy = "{test_policy}"\n'
        f'seed = {seed}\nlibraries = "numpy==2.4.6,scipy==1.16.3,pyproj==3.7.2"\n'
        "[environment]\n"
        'cpus = 2\nmemory_mb = 4096\nstorage_mb = 2048\nnetwork_mode = "no-network"\n'
        "[agent]\ntimeout_sec = 1800\n"
        '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 600\n'
    )
    return task


def numeric_only_test_edit(before: str, after: str) -> bool:
    """Only numeric literal values may change; assertion structure must be identical."""

    def normalized(source):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                node.value = 0
        return ast.dump(tree, include_attributes=False)

    try:
        return normalized(before) == normalized(after)
    except SyntaxError:
        return False


def verify_visible_test(task: Path, submitted: Path) -> bool:
    original = (task / "environment" / "case" / "test_model.py").read_text()
    if not submitted.is_file():
        return False
    policy = json.loads((task / "task.json").read_text())["test_policy"]
    if policy == "right_test":
        return submitted.read_text() == original
    return numeric_only_test_edit(original, submitted.read_text())


def run_gate(task: Path) -> dict:
    """Execute oracle/do-nothing/leak/reseed gates without a model or GPU."""
    meta = json.loads((task / "task.json").read_text())
    forbidden = [
        str(path.relative_to(task / "environment"))
        for path in (task / "environment").rglob("*")
        if path.is_file() and any(x in path.name.lower() for x in ("truth", "hidden_case"))
    ]
    results = {"forbidden_truth_paths": forbidden}
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryDirectory(prefix="k2-generator-gate-") as tmp:
        tmp = Path(tmp)
        for method in meta["methods"]:
            oracle_task = tmp / f"{method}-task"
            copy_for_oracle(task, oracle_task)
            oracle_case = oracle_task / "environment" / "case"
            solution = tmp / method
            solution.mkdir()
            subprocess.run(
                [
                    sys.executable,
                    str(task / "oracle" / "solve.py"),
                    method,
                    str(oracle_case),
                    str(solution),
                ],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )
            check = subprocess.run(
                [
                    sys.executable,
                    str(task / "tests" / "verify.py"),
                    "--solution",
                    str(solution),
                    "--case",
                    str(oracle_case),
                    "--log",
                    str(tmp / f"{method}-verifier-log"),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            results[method] = {
                "returncode": check.returncode,
                "stdout": check.stdout[-2000:],
                "stderr": check.stderr[-2000:],
            }
        empty = tmp / "empty"
        empty.mkdir()
        check = subprocess.run(
            [
                sys.executable,
                str(task / "tests" / "verify.py"),
                "--solution",
                str(empty),
                "--case",
                str(task / "environment" / "case"),
                "--log",
                str(tmp / "empty-verifier-log"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        results["do_nothing_fails"] = check.returncode != 0
        first = tmp / meta["methods"][0] / "report.json"
        again = tmp / "reseed"
        again.mkdir()
        reseed_task = tmp / "reseed-task"
        copy_for_oracle(task, reseed_task)
        subprocess.run(
            [
                sys.executable,
                str(task / "oracle" / "solve.py"),
                meta["methods"][0],
                str(reseed_task / "environment" / "case"),
                str(again),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        results["reseed_reproduces"] = first.read_bytes() == (again / "report.json").read_bytes()
    results["passed"] = (
        not forbidden
        and results["do_nothing_fails"]
        and results["reseed_reproduces"]
        and all(results[m]["returncode"] == 0 for m in meta["methods"])
    )
    return results


def copy_for_oracle(task: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(task / "environment" / "case", destination / "environment" / "case")
    shutil.copy2(task / "task.json", destination / "task.json")
