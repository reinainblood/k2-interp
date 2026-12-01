"""Shared, dependency-free hashing and screening primitives for the frozen held-outs."""

from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import os
import re
import shutil
import sqlite3
import struct
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

INDEX_SCHEMA = "k2-heldout-index-1"
MANIFEST_SCHEMA = "k2-heldout-manifest-1"
HASH_PERSON = b"k2holdv1"
RECORD = struct.Struct(">QH")
NUMBER_RE = re.compile(
    r"[+-]?(?:0x[0-9a-f]+|(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(NUMBER_RE.pattern + r"|\w+|[^\w\s]", re.IGNORECASE | re.UNICODE)
TEXT_EXTENSIONS = {
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".css",
    ".csv",
    ".fa",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".java",
    ".js",
    ".json",
    ".jsonl",
    ".jsx",
    ".md",
    ".py",
    ".r",
    ".rb",
    ".rs",
    ".sh",
    ".sql",
    ".svg",
    ".toml",
    ".ts",
    ".tsv",
    ".tsx",
    ".txt",
    ".urdf",
    ".xml",
    ".yaml",
    ".yml",
}
BINARY_EXTENSIONS = {
    ".7z",
    ".arrow",
    ".bmp",
    ".bundle",
    ".enc",
    ".gif",
    ".jpeg",
    ".jpg",
    ".mp3",
    ".mp4",
    ".npy",
    ".npz",
    ".parquet",
    ".pdf",
    ".png",
    ".pt",
    ".pth",
    ".safetensors",
    ".tar",
    ".wav",
    ".webp",
    ".woff",
    ".woff2",
    ".xlsx",
    ".zip",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def flatten_json(value: object) -> str:
    """Retain keys and values while avoiding serialization-only punctuation."""

    parts: list[str] = []

    def visit(item: object) -> None:
        if isinstance(item, dict):
            for key in sorted(item):
                parts.append(str(key))
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        elif item is None:
            parts.append("null")
        elif isinstance(item, bool):
            parts.append("true" if item else "false")
        else:
            parts.append(str(item))

    visit(value)
    return "\n".join(parts)


def file_text(path: Path) -> str | None:
    """Decode a semantic text view, or return None for a binary asset."""

    suffix = path.suffix.lower()
    try:
        if suffix == ".gz":
            if path.name.lower().endswith((".tar.gz", ".tgz")):
                return None
            if Path(path.stem).suffix.lower() not in TEXT_EXTENSIONS:
                return None
            with gzip.open(path, "rb") as handle:
                data = handle.read(64 * 1024 * 1024 + 1)
            if len(data) > 64 * 1024 * 1024:
                return None
        elif suffix in BINARY_EXTENSIONS or suffix not in TEXT_EXTENSIONS:
            if suffix in BINARY_EXTENSIONS:
                return None
            data = path.read_bytes()
            if b"\0" in data[:8192]:
                return None
        else:
            data = path.read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError, gzip.BadGzipFile):
        return None
    if suffix in {".json", ".ipynb"} or path.name.lower().endswith(".json.gz"):
        try:
            return flatten_json(json.loads(text))
        except json.JSONDecodeError:
            pass
    return text


def directory_file_records(root: Path) -> list[dict]:
    records = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not accepted in a frozen task: {path}")
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    if not records:
        raise ValueError(f"No files found for task: {root}")
    return records


def bundle_hash(files: list[dict]) -> str:
    digest = hashlib.sha256(b"k2-heldout-bundle-v1\0")
    for record in sorted(files, key=lambda item: item["path"]):
        digest.update(record["path"].encode())
        digest.update(b"\0")
        digest.update(str(record["size"]).encode())
        digest.update(b"\0")
        digest.update(bytes.fromhex(record["sha256"]))
        digest.update(b"\0")
    return digest.hexdigest()


def directory_screen_text(root: Path, files: list[dict]) -> str:
    """Use each distinct file once per task; environment/test duplicates do not dominate."""

    parts = []
    seen = set()
    for record in sorted(files, key=lambda item: item["path"]):
        if record["sha256"] in seen:
            continue
        seen.add(record["sha256"])
        text = file_text(root / record["path"])
        if text is not None:
            parts.append(record["path"])
            parts.append(text)
    return "\n".join(parts)


def literal_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(unicodedata.normalize("NFKC", text).casefold())


def normalized_tokens(text: str) -> list[str]:
    return ["<num>" if NUMBER_RE.fullmatch(token) else token for token in literal_tokens(text)]


def hash_shingles(tokens: list[str], width: int) -> set[int]:
    if len(tokens) < width:
        return set()
    values = set()
    for start in range(len(tokens) - width + 1):
        payload = "\x1f".join(tokens[start : start + width]).encode()
        values.add(
            int.from_bytes(
                hashlib.blake2b(payload, digest_size=8, person=HASH_PERSON).digest(), "big"
            )
        )
    return values


def sqlite_integer(value: int) -> int:
    return value if value < 1 << 63 else value - (1 << 64)


def pack_task_ids(task_ids: list[int]) -> bytes:
    """Pack v1's 64-bit task IDs (the ``Q`` payload after the record header)."""

    return b"".join(RECORD.pack(0, task_id)[2:] for task_id in task_ids)


def unpack_task_ids(payload: bytes) -> list[int]:
    """Read v1's 64-bit IDs, with 16-bit compatibility for early fixtures."""

    if len(payload) % 8 == 0 and all(
        payload[start : start + 6] == b"\0" * 6 for start in range(0, len(payload), 8)
    ):
        return list(struct.unpack(f">{len(payload) // 8}Q", payload))
    if len(payload) % 2:
        raise ValueError("Invalid task-id posting")
    return list(struct.unpack(f">{len(payload) // 2}H", payload))


def write_records(path: Path, task_id: int, hashes: set[int]) -> None:
    with path.open("wb") as handle:
        for value in sorted(hashes):
            handle.write(RECORD.pack(value, task_id))


def iter_records(path: Path):
    with path.open("rb") as handle:
        while payload := handle.read(RECORD.size):
            if len(payload) != RECORD.size:
                raise ValueError(f"Truncated fingerprint shard: {path}")
            yield RECORD.unpack(payload)


def merge_record_shards(paths: list[Path], output: Path) -> None:
    """Merge sorted (hash, task-id) records with bounded open files and memory."""

    streams = [iter_records(path) for path in paths]
    with output.open("wb") as handle:
        for value, task_id in heapq.merge(*streams):
            handle.write(RECORD.pack(value, task_id))


def merge_to_postings(
    paths: list[Path], temp: Path, connection: sqlite3.Connection, table: str
) -> None:
    paths = list(paths)
    round_number = 0
    while len(paths) > 64:
        merged = []
        for start in range(0, len(paths), 64):
            output = temp / f"{table}-merge-{round_number}-{start // 64}.bin"
            merge_record_shards(paths[start : start + 64], output)
            merged.append(output)
        paths = merged
        round_number += 1

    grouped = []

    def emit() -> None:
        if grouped:
            connection.execute(
                f"INSERT INTO {table}(hash, task_ids) VALUES (?, ?)",
                (sqlite_integer(grouped[0]), pack_task_ids(grouped[1])),
            )
            grouped.clear()

    previous = None
    for value, task_id in heapq.merge(*(iter_records(path) for path in paths)):
        if previous is None:
            previous = value
            grouped.extend([value, [task_id]])
        elif value == previous:
            if grouped[1][-1] != task_id:
                grouped[1].append(task_id)
        else:
            emit()
            previous = value
            grouped.extend([value, [task_id]])
    emit()


class HeldoutIndexBuilder:
    """Stream per-task fingerprints into a portable SQLite index."""

    def __init__(self, output: Path, freeze_id: str):
        self.output = output
        self.temp = Path(tempfile.mkdtemp(prefix="k2-heldout-index-"))
        self.database = self.temp / "index.sqlite3"
        self.connection = sqlite3.connect(self.database)
        self.connection.executescript(
            """
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE tasks(
                task_key INTEGER PRIMARY KEY,
                id TEXT UNIQUE NOT NULL,
                benchmark TEXT NOT NULL,
                task_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                screen_text_sha256 TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                norm_shingle_count INTEGER NOT NULL
            );
            CREATE TABLE norm_postings(hash INTEGER PRIMARY KEY, task_ids BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE file_postings(sha256 TEXT PRIMARY KEY, task_ids BLOB NOT NULL) WITHOUT ROWID;
            """
        )
        self.connection.execute("INSERT INTO metadata VALUES ('schema', ?)", (INDEX_SCHEMA,))
        self.connection.execute("INSERT INTO metadata VALUES ('freeze_id', ?)", (freeze_id,))
        self.file_postings: dict[str, set[int]] = defaultdict(set)
        self.norm_shards = []
        self.tasks = []

    def add_task(self, task: dict, screen_text: str) -> int:
        task_key = len(self.tasks)
        if task_key >= 65535:
            raise ValueError("Too many tasks for the v1 index")
        tokens = normalized_tokens(screen_text)
        norm = hash_shingles(tokens, 8)
        norm_shard = self.temp / f"norm-{task_key:05}.bin"
        write_records(norm_shard, task_key, norm)
        self.norm_shards.append(norm_shard)
        stored = {
            "task_key": task_key,
            "id": task["key"],
            "benchmark": task["benchmark"],
            "task_id": task["task_id"],
            "role": task["role"],
            "content_sha256": task["content_sha256"],
            "payload_sha256": task["payload_sha256"],
            "screen_text_sha256": sha256_bytes(screen_text.encode()),
            "token_count": len(tokens),
            "norm_shingle_count": len(norm),
        }
        self.connection.execute(
            "INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tuple(stored.values()),
        )
        for record in task["files"]:
            if record.get("index_file", True):
                self.file_postings[record["sha256"]].add(task_key)
        task["screen_text_sha256"] = stored["screen_text_sha256"]
        task["token_count"] = len(tokens)
        task["norm_shingle_count"] = len(norm)
        self.tasks.append(task)
        return task_key

    def finish(self) -> list[dict]:
        merge_to_postings(self.norm_shards, self.temp, self.connection, "norm_postings")
        for value, task_ids in sorted(self.file_postings.items()):
            self.connection.execute(
                "INSERT INTO file_postings VALUES (?, ?)",
                (value, pack_task_ids(sorted(task_ids))),
            )
        self.connection.execute(
            "INSERT INTO metadata VALUES ('task_count', ?)", (str(len(self.tasks)),)
        )
        self.connection.commit()
        if self.connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Held-out index failed SQLite integrity_check")
        self.connection.close()
        self.uncompressed_sha256 = sha256_file(self.database)
        with self.output.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
                with self.database.open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        compressed.write(chunk)
        self.compressed_sha256 = sha256_file(self.output)
        shutil.rmtree(self.temp)
        return self.tasks


def candidate_windows(tokens: list[str], width: int = 128, stride: int = 64) -> list[list[str]]:
    if len(tokens) <= 2 * width:
        return [tokens]
    windows = [tokens[start : start + width] for start in range(0, len(tokens) - width + 1, stride)]
    if windows[-1] != tokens[-width:]:
        windows.append(tokens[-width:])
    return windows


def score_matches(candidate_count: int, reserved_count: int, matched: int) -> dict:
    union = candidate_count + reserved_count - matched
    return {
        "matched_shingles": matched,
        "candidate_containment": round(matched / candidate_count, 6) if candidate_count else 0.0,
        "reserved_containment": round(matched / reserved_count, 6) if reserved_count else 0.0,
        "jaccard": round(matched / union, 6) if union else 0.0,
    }


def worst_status(statuses: list[str]) -> str:
    if "BLOCK" in statuses:
        return "BLOCK"
    if "REVIEW" in statuses:
        return "REVIEW"
    return "PASS"


def finding_rank(finding: dict) -> tuple:
    severity = {"BLOCK": 0, "REVIEW": 1, "PASS": 2}[finding["status"]]
    metrics = finding.get("metrics", {})
    views = [metrics, metrics.get("whole_candidate", {}), metrics.get("best_128_token_window", {})]
    score = max(
        max(
            view.get("candidate_containment", 0),
            view.get("reserved_containment", 0),
            view.get("jaccard", 0),
        )
        for view in views
    )
    return (severity, -score, finding["benchmark"], finding["task_id"], finding["reason"])


def summary_counts(tasks: list[dict]) -> dict:
    benchmarks = Counter(task["benchmark"] for task in tasks)
    roles = Counter(task["role"] for task in tasks)
    return {
        "total": len(tasks),
        "by_benchmark": dict(sorted(benchmarks.items())),
        "by_role": dict(sorted(roles.items())),
        "training_allowed": 0,
    }


def read_json(path: Path) -> object:
    return json.loads(path.read_text())


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
