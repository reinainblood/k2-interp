#!/usr/bin/env python3
"""Fail when a generated task or training trajectory resembles a frozen eval.

Examples:
    python3 scripts/check_heldout_leak.py generated-task/
    python3 scripts/check_heldout_leak.py trajectory.json --report result.json
    python3 scripts/check_heldout_leak.py training.jsonl --jsonl --report audit.json

Exit 0 means PASS. BLOCK and REVIEW both exit 1 by default. --allow-review is
for interactive triage only and must not be used as a training-data gate.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from heldout_common import (
    INDEX_SCHEMA,
    atomic_json,
    bundle_hash,
    candidate_windows,
    canonical_json,
    directory_file_records,
    directory_screen_text,
    file_text,
    finding_rank,
    flatten_json,
    hash_shingles,
    normalized_tokens,
    score_matches,
    sha256_bytes,
    sha256_file,
    sqlite_integer,
    unpack_task_ids,
    worst_status,
)

ROOT = Path(__file__).resolve().parents[1]


class FrozenLeakChecker:
    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.temporary = tempfile.TemporaryDirectory(prefix="k2-heldout-check-")
        database = Path(self.temporary.name) / "index.sqlite3"
        with gzip.open(index_path, "rb") as source, database.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        checksum = index_path.with_name(index_path.name[: -len(".gz")] + ".sha256")
        if checksum.is_file():
            expected = checksum.read_text().split()[0]
            if sha256_file(database) != expected:
                raise ValueError("Held-out index checksum mismatch")
        self.connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        self.connection.row_factory = sqlite3.Row
        schema = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema'"
        ).fetchone()[0]
        if schema != INDEX_SCHEMA:
            raise ValueError(f"Unsupported held-out index schema: {schema}")
        self.tasks = [
            dict(row) for row in self.connection.execute("SELECT * FROM tasks ORDER BY task_key")
        ]
        self.by_content = self._task_map("content_sha256")
        self.by_payload = self._task_map("payload_sha256")
        self.by_screen = self._task_map("screen_text_sha256")
        self.by_id: dict[str, list[int]] = defaultdict(list)
        for task in self.tasks:
            self.by_id[task["task_id"].casefold()].append(task["task_key"])
        alternatives = sorted(
            (task["task_id"] for task in self.tasks), key=lambda value: (-len(value), value)
        )
        self.id_pattern = re.compile(
            r"(?<![\w])(?:" + "|".join(re.escape(value) for value in alternatives) + r")(?![\w])",
            re.IGNORECASE,
        )

    def close(self) -> None:
        self.connection.close()
        self.temporary.cleanup()

    def _task_map(self, field: str) -> dict[str, list[int]]:
        result = defaultdict(list)
        for task in self.tasks:
            result[task[field]].append(task["task_key"])
        return result

    def _finding(
        self, task_key: int, status: str, reason: str, metrics: dict | None = None, **extra
    ) -> dict:
        task = self.tasks[task_key]
        return {
            "status": status,
            "reason": reason,
            "benchmark": task["benchmark"],
            "task_id": task["task_id"],
            "key": task["id"],
            "role": task["role"],
            "metrics": metrics or {},
            **extra,
        }

    @staticmethod
    def _chunks(values: list[int], size: int = 900):
        for start in range(0, len(values), size):
            yield values[start : start + size]

    def _postings(self, table: str, hashes: set[int]) -> dict[int, list[int]]:
        result = {}
        for chunk in self._chunks(sorted(hashes)):
            placeholders = ",".join("?" for _ in chunk)
            rows = self.connection.execute(
                f"SELECT hash, task_ids FROM {table} WHERE hash IN ({placeholders})",
                [sqlite_integer(value) for value in chunk],
            )
            for value, payload in rows:
                result[value & ((1 << 64) - 1)] = unpack_task_ids(payload)
        return result

    @staticmethod
    def _counts(postings: dict[int, list[int]]) -> Counter:
        counts = Counter()
        for task_ids in postings.values():
            counts.update(task_ids)
        return counts

    def _near_status(self, metrics: dict, segment: bool) -> str | None:
        matched = metrics["matched_shingles"]
        candidate = metrics["candidate_containment"]
        reserved = metrics["reserved_containment"]
        jaccard = metrics["jaccard"]
        if matched >= 8 and candidate >= 0.90:
            return "BLOCK"
        if matched >= 32 and (candidate >= 0.80 or reserved >= 0.80 or jaccard >= 0.65):
            return "BLOCK"
        if segment and matched >= 16 and candidate >= 0.80:
            return "BLOCK"
        if matched >= 8 and (candidate >= 0.35 or reserved >= 0.35 or jaccard >= 0.25):
            return "REVIEW"
        if segment and matched >= 4 and candidate >= 0.60:
            return "REVIEW"
        return None

    def check(
        self,
        text: str,
        candidate_id: str,
        content_sha256: str | None = None,
        payload_sha256: str | None = None,
        file_hashes: dict[str, list[str]] | None = None,
    ) -> dict:
        findings = []
        screen_hash = sha256_bytes(text.encode())
        for reason, mapping, value in (
            ("exact_task_bundle", self.by_content, content_sha256),
            ("exact_canonical_payload", self.by_payload, payload_sha256),
            ("exact_normalized_task_text", self.by_screen, screen_hash),
        ):
            if value and value in mapping:
                for task_key in mapping[value]:
                    findings.append(self._finding(task_key, "BLOCK", reason, {"sha256": value}))

        for task_key in self.by_id.get(candidate_id.casefold(), []):
            findings.append(self._finding(task_key, "BLOCK", "reserved_candidate_id"))
        mentioned = {match.group(0).casefold() for match in self.id_pattern.finditer(text)}
        for value in sorted(mentioned):
            for task_key in self.by_id.get(value, []):
                findings.append(self._finding(task_key, "REVIEW", "reserved_id_in_text"))

        for value, paths in sorted((file_hashes or {}).items()):
            rows = self.connection.execute(
                "SELECT task_ids FROM file_postings WHERE sha256=?", (value,)
            ).fetchall()
            for row in rows:
                for task_key in unpack_task_ids(row[0]):
                    findings.append(
                        self._finding(
                            task_key,
                            "BLOCK",
                            "exact_reserved_file",
                            {"sha256": value, "candidate_paths": paths},
                        )
                    )

        tokens = normalized_tokens(text)
        norm = hash_shingles(tokens, 8)
        norm_postings = self._postings("norm_postings", norm)
        global_counts = self._counts(norm_postings)
        for task_key, count in global_counts.items():
            findings.append(
                self._finding(
                    task_key,
                    "BLOCK" if count >= 32 else "REVIEW",
                    "shared_normalized_passage",
                    {"matched_shingles": count},
                )
            )
        best_windows: dict[int, dict] = {}
        windows = candidate_windows(tokens)
        for window in windows:
            shingles = hash_shingles(window, 8)
            counts = Counter()
            for value in shingles:
                counts.update(norm_postings.get(value, []))
            for task_key, matched in counts.items():
                metrics = score_matches(
                    len(shingles), self.tasks[task_key]["norm_shingle_count"], matched
                )
                previous = best_windows.get(task_key)
                if (
                    previous is None
                    or metrics["candidate_containment"] > previous["candidate_containment"]
                ):
                    best_windows[task_key] = metrics

        near = {}
        for task_key in set(global_counts) | set(best_windows):
            global_metrics = score_matches(
                len(norm),
                self.tasks[task_key]["norm_shingle_count"],
                global_counts.get(task_key, 0),
            )
            window_metrics = best_windows.get(
                task_key,
                {
                    "matched_shingles": 0,
                    "candidate_containment": 0.0,
                    "reserved_containment": 0.0,
                    "jaccard": 0.0,
                },
            )
            global_status = self._near_status(global_metrics, segment=False)
            window_status = self._near_status(window_metrics, segment=True)
            status = worst_status(
                [status for status in (global_status, window_status) if status] or ["PASS"]
            )
            if status == "PASS":
                continue
            segment = (
                len(windows) > 1
                and window_status == status
                and window_metrics["candidate_containment"]
                >= global_metrics["candidate_containment"]
            )
            near[task_key] = self._finding(
                task_key,
                status,
                "near_duplicate_segment" if segment else "near_duplicate_task",
                {"whole_candidate": global_metrics, "best_128_token_window": window_metrics},
            )
        findings.extend(near.values())
        findings = sorted(findings, key=finding_rank)
        status = worst_status([finding["status"] for finding in findings])
        return {
            "candidate_id": candidate_id,
            "status": status,
            "training_allowed_by_this_screen": status == "PASS",
            "token_count": len(tokens),
            "norm_shingle_count": len(norm),
            "matched_reserved_tasks": len({finding["key"] for finding in findings}),
            "findings": findings,
        }


def candidate_from_file(path: Path, candidate_id: str | None = None) -> dict:
    raw = path.read_bytes()
    text = file_text(path)
    if text is None:
        text = ""
    payload_hash = None
    if path.suffix.lower() == ".json":
        try:
            value = json.loads(raw)
            payload_hash = sha256_bytes(canonical_json(value))
            text = flatten_json(value)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass
    return {
        "candidate_id": candidate_id or str(path),
        "text": text,
        "content_sha256": None,
        "payload_sha256": payload_hash,
        "file_hashes": {sha256_bytes(raw): [path.name]},
    }


def candidate_from_directory(path: Path, candidate_id: str | None = None) -> dict:
    files = directory_file_records(path)
    hashes: dict[str, list[str]] = defaultdict(list)
    for record in files:
        hashes[record["sha256"]].append(record["path"])
    text = directory_screen_text(path, files)
    return {
        "candidate_id": candidate_id or str(path),
        "text": text,
        "content_sha256": bundle_hash(files),
        "payload_sha256": sha256_bytes(text.encode()),
        "file_hashes": hashes,
    }


def jsonl_candidates(path: Path):
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            candidate_id = f"{path}:{line_number}"
            if isinstance(value, dict):
                for field in ("task_id", "instance_id", "id", "name"):
                    if field in value and isinstance(value[field], (str, int)):
                        candidate_id = str(value[field])
                        break
            yield {
                "candidate_id": candidate_id,
                "text": flatten_json(value),
                "content_sha256": None,
                "payload_sha256": sha256_bytes(canonical_json(value)),
                "file_hashes": {},
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Generated task file/directory or trajectory JSON/JSONL"
    )
    parser.add_argument("--index", type=Path, default=ROOT / "heldouts/v1/leak-index.sqlite3.gz")
    parser.add_argument(
        "--jsonl", action="store_true", help="Check every non-empty JSONL row independently"
    )
    parser.add_argument("--candidate-id", help="Optional generated task/trajectory identity")
    parser.add_argument("--report", type=Path, help="Write complete JSON findings here")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--max-findings", type=int, default=12)
    parser.add_argument(
        "--allow-review",
        action="store_true",
        help="Triage only: return zero for REVIEW. Never valid for a training gate.",
    )
    args = parser.parse_args()
    checker = FrozenLeakChecker(args.index)
    try:
        if args.jsonl:
            candidates = jsonl_candidates(args.path)
        elif args.path.is_dir():
            candidates = [candidate_from_directory(args.path, args.candidate_id)]
        else:
            candidates = [candidate_from_file(args.path, args.candidate_id)]
        results = []
        for candidate in candidates:
            result = checker.check(**candidate)
            results.append(result)
            if args.format == "text":
                print(
                    f"{result['status']} {result['candidate_id']}: {result['matched_reserved_tasks']} reserved task(s) matched"
                )
                for finding in result["findings"][: args.max_findings]:
                    print(
                        f"  {finding['status']} {finding['reason']} "
                        f"{finding['key']} role={finding['role']}"
                    )
                if len(result["findings"]) > args.max_findings:
                    print(f"  ... {len(result['findings']) - args.max_findings} more finding(s)")
        report = {
            "schema_version": "k2-heldout-leak-report-1",
            "index": str(args.index),
            "policy": "PASS alone is training-eligible with respect to this screen; REVIEW requires documented adjudication; BLOCK is excluded.",
            "status": worst_status([result["status"] for result in results]),
            "candidates": results,
        }
        if args.report:
            atomic_json(args.report, report)
        if args.format == "json":
            print(json.dumps(report, indent=2, sort_keys=True))
        failed = report["status"] == "BLOCK" or (
            report["status"] == "REVIEW" and not args.allow_review
        )
        raise SystemExit(1 if failed else 0)
    finally:
        checker.close()


if __name__ == "__main__":
    main()
