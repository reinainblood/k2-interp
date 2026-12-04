from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import write_json
from .geometry import generate as generate_geometry
from .harness import gate_task
from .integration import generate as generate_integration


def main():
    parser = argparse.ArgumentParser(prog="k2-generators")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("output", type=Path)
    generate.add_argument("--count", type=int, default=50)
    gate = sub.add_parser("gate")
    gate.add_argument("tasks", nargs="+", type=Path)
    gate.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        tasks = [
            *generate_integration(args.output / "training", args.count),
            *generate_geometry(args.output / "heldout", args.count),
        ]
        print(json.dumps({"tasks": len(tasks), "root": str(args.output)}, indent=2))
    else:
        result = {str(task): gate_task(task) for task in args.tasks}
        if args.output:
            write_json(args.output, result)
        print(json.dumps(result, indent=2))
        if not all(item["passed"] for item in result.values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
