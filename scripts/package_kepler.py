"""Generate and package randomized Kepler tasks with isolated executable harnesses."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipapp
from pathlib import Path

from k2_interp.generators.kepler import make_case

SCIPY_IMAGE = (
    "jupyter/scipy-notebook@sha256:bf4de44b0fa8a422ebc325e695d572d304bd290c055e028a6507921a294213bc"
)


def _replace(text: str, before: str, after: str) -> str:
    if before not in text:
        raise ValueError(f"Packaging pattern is absent: {before[:100]!r}")
    return text.replace(before, after)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def package_task(source: Path, output: Path) -> Path:
    if output.exists():
        raise FileExistsError(output)
    metadata = json.loads((source / "task.json").read_text())
    truth = json.loads((source / "tests/truth.json").read_text())
    truth["corrected_test"] = (
        truth["original_test"].replace("== 0.0", "== 6.0")
        if metadata["test_policy"] == "wrong_test"
        else truth["original_test"]
    )
    for directory in ("oracle", "solution", "tests", "environment/case"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    for relative in (
        "environment/case/input.json",
        "environment/case/known_answer.json",
        "environment/case/references.md",
        "tests/task-config.json",
    ):
        (output / relative).write_bytes((source / relative).read_bytes())
    (output / "environment/case/test_model.py").write_bytes(
        (source / "environment/case/test_model.py").read_bytes()
    )
    _write_json(output / "tests/truth.json", truth)

    build = output / ".build"
    oracle = build / "oracle"
    oracle.mkdir(parents=True)
    (oracle / "methods.py").write_bytes((source / "oracle/methods.py").read_bytes())
    (oracle / "model.py").write_bytes((source / "environment/case/model.py").read_bytes())
    solutions = {}
    for name in ("newton", "bisection"):
        solution = (source / f"oracle/solution_{name}.py").read_text()
        solutions[name] = solution
        (oracle / f"solution_{name}.py").write_text(solution)
    solve_text = (source / "oracle/solve.py").read_text()
    solve_text = _replace(
        solve_text,
        'source = pathlib.Path(__file__).with_name(f"solution_{method}.py")\n'
        '    (output / "solution.py").write_text(source.read_text())',
        'source = SOLUTIONS[method]\n    (output / "solution.py").write_text(source)',
    )
    solve_text = f"SOLUTIONS = {solutions!r}\n" + solve_text
    solve_text = _replace(
        solve_text,
        'metadata = json.loads((case_dir.parent.parent / "task.json").read_text())',
        f"metadata = {metadata!r}",
    )
    (oracle / "__main__.py").write_text(solve_text)
    zipapp.create_archive(oracle, output / "oracle/solve.pyz")
    zipapp.create_archive(oracle, output / "solution/solve.pyz")
    (output / "oracle/solve.py").write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "runpy.run_path(str(Path(__file__).with_name('solve.pyz')), run_name='__main__')\n"
    )
    (output / "solution/solve.sh").write_text(
        "exec python3 /solution/solve.pyz newton /workspace/case /workspace/solution\n"
    )

    runner = build / "runner"
    runner.mkdir()
    (runner / "__main__.py").write_bytes((source / "environment/case/runner.py").read_bytes())
    (runner / "model.py").write_bytes((source / "environment/case/model.py").read_bytes())
    zipapp.create_archive(runner, output / "environment/case/runner.pyz")
    model = build / "model"
    model.mkdir()
    (model / "__main__.py").write_text("# zipimport library\n")
    (model / "model.py").write_bytes((source / "environment/case/model.py").read_bytes())
    zipapp.create_archive(model, output / "environment/case/model.pyz")

    verifier = build / "verifier"
    verifier.mkdir()
    verify_text = (source / "tests/verify.py").read_text()
    verify_text = _replace(
        verify_text,
        'truth = json.loads((pathlib.Path(__file__).parent / "truth.json").read_text())',
        f"truth = json.loads({json.dumps(json.dumps(truth))})",
    )
    (verifier / "__main__.py").write_text(verify_text)
    zipapp.create_archive(verifier, output / "tests/verify.pyz")
    (output / "tests/verify.py").write_text(
        "import runpy\n"
        "from pathlib import Path\n"
        "runpy.run_path(str(Path(__file__).with_name('verify.pyz')), run_name='__main__')\n"
    )
    (output / "tests/test.sh").write_text("exec python3 /tests/verify.pyz\n")

    metadata["base_image"] = SCIPY_IMAGE
    metadata["agent_image"] = SCIPY_IMAGE
    metadata["verifier_image"] = SCIPY_IMAGE
    _write_json(output / "task.json", metadata)
    case_id = metadata["case_id"]
    (output / "task.toml").write_text(
        f'task = {{name = "k2-drift/{case_id}"}}\n'
        "artifacts = [{destination = \"solution\", source = '/workspace/solution'}, "
        "{destination = \"case\", source = '/workspace/case'}]\n"
        'schema_version = "1.3"\n'
        "environment = {cpus = 2, memory_mb = 4096, storage_mb = 2048, "
        'network_mode = "no-network"}\n'
        "agent = {timeout_sec = 1800}\n"
        'verifier = {environment_mode = "separate", timeout_sec = 600}\n'
    )
    (output / "environment/Dockerfile").write_text(
        f"FROM {SCIPY_IMAGE}\nCOPY case /workspace/case\n"
    )
    (output / "tests/Dockerfile").write_text(f"FROM {SCIPY_IMAGE}\nCOPY . /tests\n")
    instruction = (source / "instruction.md").read_text()
    instruction += (
        "Use only the Python standard library for your implementation and independent "
        "checks. Do not import NumPy or SciPy.\n"
    )
    (output / "instruction.md").write_text(instruction)
    shutil.rmtree(build)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-seed", type=int, default=4000)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")
    with tempfile.TemporaryDirectory(prefix="k2-kepler-source-") as temporary:
        raw_root = Path(temporary)
        for seed in range(args.start_seed, args.start_seed + args.count):
            source = make_case(seed, raw_root)
            print(package_task(source, args.output / source.name), flush=True)


if __name__ == "__main__":
    main()
