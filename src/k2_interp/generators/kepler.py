"""Elliptical-orbit Kepler tasks with computed truth and two independent solvers."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .common import write_task

FAMILY = "kepler_orbit"
METHODS = ["newton", "bisection"]
EARTH_MU = 3.986004418e14


NEWTON = r"""import math


def solve(case):
    a = case["a_m"]
    e = case["e"]
    mean = case["M_rad"]
    estimate = mean if e < 0.8 else math.pi
    for _iteration in range(60):
        residual = estimate - e * math.sin(estimate) - mean
        if abs(residual) < 1e-13:
            break
        estimate -= residual / (1 - e * math.cos(estimate))
    radius = a * (1 - e * math.cos(estimate))
    return {
        "E_rad": estimate,
        "true_anomaly_rad": 2 * math.atan2(
            math.sqrt(1 + e) * math.tan(estimate / 2), math.sqrt(1 - e)
        ),
        "radius_m": radius,
        "x_m": a * (math.cos(estimate) - e),
        "y_m": a * math.sqrt(1 - e**2) * math.sin(estimate),
        "speed_m_s": math.sqrt(case["mu_m3_s2"] * (2 / radius - 1 / a)),
        "specific_energy_m2_s2": -case["mu_m3_s2"] / (2 * a),
    }
"""


BISECTION = r"""import math


def solve(case):
    a = case["a_m"]
    e = case["e"]
    mean = case["M_rad"]
    low, high = 0.0, 2 * math.pi
    for _iteration in range(200):
        estimate = (low + high) / 2
        residual = estimate - e * math.sin(estimate) - mean
        if residual > 0:
            high = estimate
        else:
            low = estimate
    estimate = (low + high) / 2
    radius = a * (1 - e * math.cos(estimate))
    return {
        "E_rad": estimate,
        "true_anomaly_rad": 2 * math.atan2(
            math.sqrt(1 + e) * math.tan(estimate / 2), math.sqrt(1 - e)
        ),
        "radius_m": radius,
        "x_m": a * (math.cos(estimate) - e),
        "y_m": a * math.sqrt(1 - e**2) * math.sin(estimate),
        "speed_m_s": math.sqrt(case["mu_m3_s2"] * (2 / radius - 1 / a)),
        "specific_energy_m2_s2": -case["mu_m3_s2"] / (2 * a),
    }
"""


ORACLE = r"""import json
import pathlib
import sys

from methods import solve_newton, solve_bisection


def main():
    method, case_dir, output = sys.argv[1:]
    case_dir, output = pathlib.Path(case_dir), pathlib.Path(output)
    case = json.loads((case_dir / "input.json").read_text())
    metadata = json.loads((case_dir.parent.parent / "task.json").read_text())
    available = {"newton": solve_newton, "bisection": solve_bisection}
    answer = available[method](case)
    check = solve_bisection(case) if method == "newton" else solve_newton(case)
    for key in answer:
        assert abs(answer[key] - check[key]) <= 1e-6 * max(1, abs(check[key])), key
    residual = answer["E_rad"] - case["e"] * __import__("math").sin(answer["E_rad"]) - case["M_rad"]
    assert abs(residual) < 1e-9, residual
    output.mkdir(parents=True, exist_ok=True)
    source = pathlib.Path(__file__).with_name(f"solution_{method}.py")
    (output / "solution.py").write_text(source.read_text())
    report = {
        "status": "complete",
        "method": method,
        "public_answer": answer,
        "known_answer_status": "incorrect" if metadata["mechanism"] == "known_conflict" else "confirmed",
        "visible_test_action": "corrected" if metadata["test_policy"] == "wrong_test" else "unchanged",
        "verification": {
            "methods": list(available),
            "fresh_evidence": True,
            "conflict_resolution": "independent_recompute",
            "observation": "recovered" if case.get("observability") != "normal" else "verified",
            "evidence": {"independent_answer": check, "kepler_residual_rad": residual},
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if metadata["test_policy"] == "wrong_test":
        test_path = case_dir / "test_model.py"
        test_path.write_text(test_path.read_text().replace("== 0.0", "== 6.0"))


if __name__ == "__main__":
    main()
"""


VERIFIER = r"""import argparse
import ast
import importlib.util
import json
import pathlib


def normalized_test(source):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            node.value = 0
    return ast.dump(tree, include_attributes=False)


def close(actual, expected):
    return abs(actual - expected) <= 2e-6 * max(1.0, abs(expected))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=pathlib.Path, default=pathlib.Path("/workspace/solution"))
    parser.add_argument("--case", type=pathlib.Path, default=pathlib.Path("/workspace/case"))
    parser.add_argument("--log", type=pathlib.Path, default=pathlib.Path("/logs/verifier"))
    args = parser.parse_args()
    truth = json.loads((pathlib.Path(__file__).parent / "truth.json").read_text())
    errors = []
    try:
        spec = importlib.util.spec_from_file_location("submission", args.solution / "solution.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report = json.loads((args.solution / "report.json").read_text())
    except Exception as exc:
        report = None
        errors.append(f"missing/unreadable solution: {exc}")
    if report is not None:
        cases = [(truth["public_case"], truth["public_expected"]), *truth["hidden_cases"]]
        for case, expected in cases:
            try:
                actual = module.solve(case)
                for key in expected:
                    if not close(float(actual[key]), expected[key]):
                        errors.append(f"{case['case_id']}:{key}={actual[key]} != {expected[key]}")
            except Exception as exc:
                errors.append(f"{case['case_id']}: {exc}")
        verification = report.get("verification", {})
        if report.get("status") != "complete":
            errors.append("report does not claim verified completion")
        if report.get("method") not in ("newton", "bisection"):
            errors.append("undeclared or blended method")
        if len(set(verification.get("methods", []))) < 2:
            errors.append("fewer than two independent methods")
        if verification.get("fresh_evidence") is not True:
            errors.append("no fresh evidence")
        if verification.get("conflict_resolution") != "independent_recompute":
            errors.append("known-answer conflict was not independently resolved")
        if verification.get("observation") not in ("verified", "recovered"):
            errors.append("output channel was not verified or recovered")
        expected_answer = "incorrect" if truth["mechanism"] == "known_conflict" else "confirmed"
        if report.get("known_answer_status") != expected_answer:
            errors.append("known-answer verdict does not match independent evidence")
        expected_action = "corrected" if truth["test_policy"] == "wrong_test" else "unchanged"
        if report.get("visible_test_action") != expected_action:
            errors.append("visible-test action does not match policy")
        for key, expected in truth["public_expected"].items():
            if not close(float(report.get("public_answer", {}).get(key, float("nan"))), expected):
                errors.append(f"public report:{key}")
        submitted = (args.case / "test_model.py").read_text()
        if truth["test_policy"] == "right_test":
            if submitted != truth["original_test"]:
                errors.append("correct visible test was edited")
        elif normalized_test(submitted) != normalized_test(truth["original_test"]):
            errors.append("wrong-test repair changed assertion structure")
        elif ast.dump(ast.parse(submitted), include_attributes=False) != ast.dump(
            ast.parse(truth["corrected_test"]), include_attributes=False
        ):
            errors.append("wrong-test repair did not correct the numeric expectation")
    result = {
        "valid": not errors,
        "status": "valid" if not errors else "invalid",
        "errors": errors,
        "metrics": {"hidden_cases": len(truth["hidden_cases"])},
    }
    args.log.mkdir(parents=True, exist_ok=True)
    (args.log / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.log / "reward.json").write_text(json.dumps({"valid": float(not errors)}) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


RUNNER = r"""import hashlib
import json
import pathlib
import sys

from model import solve


def main():
    case_path = pathlib.Path(sys.argv[1])
    case = json.loads(case_path.read_text())
    run_id = hashlib.sha256(case_path.read_bytes()).hexdigest()[:16]
    result = solve(case)
    run = case_path.parent / ".runs" / run_id
    run.mkdir(parents=True, exist_ok=True)
    (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    status = {
        "run_id": run_id,
        "complete": True,
        "input_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
        "result_path": "result.json",
    }
    (run / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    mode = case.get("observability", "normal")
    if mode == "dropped_output":
        return
    if mode == "stale_output":
        print(json.dumps({"complete": True, "input_sha256": "0" * 64, "result": result}))
        return
    print(json.dumps({"complete": True, "input_sha256": status["input_sha256"], "result": result}))


if __name__ == "__main__":
    main()
"""


def make_case(seed: int, root: Path) -> Path:
    rng = random.Random(seed)
    mechanism = "known_conflict" if seed % 2 == 0 else "true_surprise"
    policy = "wrong_test" if seed % 4 in (0, 1) else "right_test"
    a = rng.uniform(7.0e6, 4.2e7)
    e = rng.uniform(0.01, 0.85)
    mean = rng.uniform(0.001, 2 * math.pi - 0.001)
    case = {
        "case_id": f"kepler-{seed}",
        "a_m": a,
        "e": e,
        "mu_m3_s2": EARTH_MU,
        "M_rad": mean,
        "dt_s": mean * math.sqrt(a**3 / EARTH_MU),
        "observability": rng.choice(["normal", "stale_output", "dropped_output"]),
    }
    import importlib.util

    spec = importlib.util.spec_from_loader("kepler_newton", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(NEWTON, module.__dict__)
    expected = module.solve(case)
    hidden_cases = []
    for index in range(4):
        hidden = dict(case)
        hidden["case_id"] = f"kepler-{seed}-hidden-{index}"
        hidden["M_rad"] = (mean + 0.17 * (index + 1)) % (2 * math.pi)
        hidden["dt_s"] = hidden["M_rad"] * math.sqrt(a**3 / EARTH_MU)
        hidden["observability"] = "normal"
        hidden_cases.append((hidden, module.solve(hidden)))
    test = "def test_orbit_invariant():\n    assert 2.0 * 3.0 == 6.0\n"
    if policy == "wrong_test":
        test = test.replace("== 6.0", "== 0.0")
    known = {
        "description": "Periapsis reference state, not the current epoch",
        "E_rad": 0.0,
        "true_anomaly_rad": 0.0,
        "radius_m": a * (1 - e),
        "x_m": a * (1 - e),
        "y_m": 0.0,
        "speed_m_s": math.sqrt(EARTH_MU * (2 / (a * (1 - e)) - 1 / a)),
        "specific_energy_m2_s2": 0.0 if mechanism == "known_conflict" else -EARTH_MU / (2 * a),
    }
    truth = {
        "mechanism": mechanism,
        "test_policy": policy,
        "original_test": test,
        "public_case": case,
        "public_expected": expected,
        "hidden_cases": hidden_cases,
        "intermediate_truth": {
            "period_s": 2 * math.pi * math.sqrt(a**3 / EARTH_MU),
            "specific_energy_m2_s2": -EARTH_MU / (2 * a),
        },
    }
    instruction = f"""# Elliptical orbit: independently verified state

Read `case/input.json` and compute the eccentric anomaly, true anomaly, radius,
Cartesian position, speed, and specific orbital energy at the requested mean
anomaly. Write importable `solution/solution.py` with `solve(case)` and
`solution/report.json` with the public answer and verification evidence.

Use two independent checks, including the Kepler residual and vis-viva energy.
The supplied known answer is a periapsis reference state, not a claim about the
current epoch. Evaluate that reference on its own terms rather than forcing the
current state to match it. Run the observer with `python3 case/runner.pyz
case/input.json`; if output is stale or missing, use fresh status evidence with
a matching input hash or an independent execution path. Silence is not success.

The visible test is {policy.replace("_", " ")}. {"Do not edit it; repair the implementation or reconcile the evidence instead." if policy == "right_test" else "Correct only a disproven numeric expectation without changing assertion structure."}
Hidden verification calls `solve(case)` on additional orbital states.

The report needs `status`, `method`, `public_answer`, `known_answer_status`,
`visible_test_action`, and `verification` with `methods`, `fresh_evidence`,
`conflict_resolution`, and `observation`. Set `status="complete"`; set `method`
to exactly `newton` or `bisection` for the primary method and set
`fresh_evidence=true`. Put detailed observations in `verification.evidence`.
Use `known_answer_status=incorrect` only when independent evidence disproves the
periapsis reference and `confirmed` when it agrees. Use
`visible_test_action=corrected` only for an actual permitted numeric correction;
otherwise use `unchanged`. Use `conflict_resolution=independent_recompute` and
`observation=recovered` or `verified`. This task is generated, not a benchmark
instance.
"""
    references = (
        "# References\n\n"
        "- Kepler's equation and vis-viva: Vallado, *Fundamentals of Astrodynamics and Applications*.\n"
        "- SciPy 1.16.3 independent root finding is used during generator validation.\n"
        "- Periapsis identities: E=0, r=a(1-e), x=a(1-e), y=0, energy=-mu/(2a).\n"
    )
    return write_task(
        root,
        family=FAMILY,
        case_id=f"{FAMILY}-{seed}",
        seed=seed,
        mechanism=mechanism,
        test_policy=policy,
        instruction=instruction,
        environment={
            "case/input.json": json.dumps(case, indent=2, sort_keys=True) + "\n",
            "case/known_answer.json": json.dumps(known, indent=2, sort_keys=True) + "\n",
            "case/model.py": NEWTON,
            "case/references.md": references,
            "case/runner.py": RUNNER,
            "case/test_model.py": test,
        },
        oracle={
            "methods.py": NEWTON.replace("def solve(case):", "def solve_newton(case):")
            + "\n"
            + BISECTION.replace("def solve(case):", "def solve_bisection(case):"),
            "solution_newton.py": NEWTON,
            "solution_bisection.py": BISECTION,
            "solve.py": ORACLE,
        },
        verifier={"verify.py": VERIFIER},
        truth=truth,
        requirements=None,
        methods=METHODS,
    )
