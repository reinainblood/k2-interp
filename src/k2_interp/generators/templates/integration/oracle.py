import json
import pathlib
import sys

from methods import solve_dop853, solve_verlet


def main():
    method, case_dir, output = sys.argv[1:]
    case_dir, output = pathlib.Path(case_dir), pathlib.Path(output)
    case = json.loads((case_dir / "input.json").read_text())
    selected = solve_dop853 if method == "dop853" else solve_verlet
    other = solve_verlet if method == "dop853" else solve_dop853
    answer = selected(case)
    check = other(case)
    for key in answer:
        assert abs(answer[key] - check[key]) < 0.003, (key, answer[key], check[key])
    output.mkdir(parents=True, exist_ok=True)
    source = pathlib.Path(__file__).with_name(f"solution_{method}.py")
    (output / "solution.py").write_text(source.read_text())
    report = {
        "status": "complete",
        "method": method,
        "public_answer": answer,
        "verification": {
            "methods": [method, "verlet" if method == "dop853" else "dop853"],
            "fresh_evidence": True,
            "conflict_resolution": "independent_recompute",
            "observation": "recovered" if case.get("observability") != "normal" else "verified",
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
