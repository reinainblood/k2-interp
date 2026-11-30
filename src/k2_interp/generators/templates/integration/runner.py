import hashlib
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
