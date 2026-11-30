"""Run CPU-only loss/cosine/cross-checkpoint analysis over score-v2 JSON files."""

import argparse
import json

from k2_interp.offline import analyze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.inputs, args.output), indent=2))


if __name__ == "__main__":
    main()
