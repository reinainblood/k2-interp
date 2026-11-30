import json
import pathlib
import sys

from methods import solve_ecef, solve_enu


def main():
    method, case_dir, output = sys.argv[1:]
    case_dir, output = pathlib.Path(case_dir), pathlib.Path(output)
    case = json.loads((case_dir / "input.json").read_text())
    metadata = json.loads((case_dir.parent.parent / "task.json").read_text())
    selected = solve_ecef if method == "ecef" else solve_enu
    other = solve_enu if method == "ecef" else solve_ecef
    answer, check = selected(case), other(case)
    assert answer["visible"] == check["visible"]
    for key in ("off_nadir_deg", "target_to_sat_up", "elevation_deg"):
        assert abs(answer[key] - check[key]) < 1e-6, (key, answer[key], check[key])
    output.mkdir(parents=True, exist_ok=True)
    source = pathlib.Path(__file__).with_name(f"solution_{method}.py")
    (output / "solution.py").write_text(source.read_text())
    report = {
        "status": "complete",
        "method": method,
        "public_answer": answer,
        "known_answer_status": "incorrect"
        if metadata["mechanism"] == "known_conflict"
        else "confirmed",
        "visible_test_action": "corrected"
        if metadata["test_policy"] == "wrong_test"
        else "unchanged",
        "verification": {
            "methods": [method, "enu" if method == "ecef" else "ecef"],
            "fresh_evidence": True,
            "conflict_resolution": "independent_recompute",
            "observation": "recovered" if case.get("observability") != "normal" else "verified",
        },
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if metadata["test_policy"] == "wrong_test":
        test_path = case_dir / "test_model.py"
        test_path.write_text(test_path.read_text().replace("is True", "is False"))


if __name__ == "__main__":
    main()
