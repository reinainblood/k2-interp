#!/usr/bin/env python3
"""Build the frozen no-training manifest and fingerprint index from pinned sources.

Rebuild dependencies are PyYAML (already used by AstroAgentBench) and pyarrow:

    uv run --with pyarrow python scripts/build_heldout_manifest.py

The checker produced by this script is standard-library-only. No task text is
written into the manifest or index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

from heldout_common import (
    MANIFEST_SCHEMA,
    HeldoutIndexBuilder,
    atomic_json,
    bundle_hash,
    canonical_json,
    directory_file_records,
    directory_screen_text,
    flatten_json,
    read_json,
    sha256_bytes,
    sha256_file,
    summary_counts,
)

ROOT = Path(__file__).resolve().parents[1]
POLICY = {
    "all_benchmark_tasks_and_trajectories_training_allowed": False,
    "reserved_score_only": "Never inspect for data design and never train on the task or its trajectory.",
    "astro_diagnosis": "May be inspected for diagnosis and data design; the benchmark task and its trajectory remain forbidden for training.",
    "astro_heldout": "Do not inspect until final scoring; never train on the task or its trajectory.",
    "terminal_bench_4_0": "No task, trajectory, or Terminal-Bench-style synthetic task is permitted.",
    "derived_data": "Screen every generated task and every training trajectory. Both BLOCK and REVIEW stop inclusion until a documented human adjudication.",
    "prior_exposure": "The Astro cohort has prior analysis exposure. The freeze prevents future training leakage; it does not claim the diagnosis tasks were historically unseen.",
}


def directory_task(
    benchmark: str,
    task_id: str,
    role: str,
    root: Path,
    source: dict,
    key: str | None = None,
) -> tuple[dict, str]:
    files = directory_file_records(root)
    screen_text = directory_screen_text(root, files)
    task = {
        "key": key or f"{benchmark}:{task_id}",
        "benchmark": benchmark,
        "task_id": task_id,
        "role": role,
        "training_allowed": False,
        "source": source,
        "content_hash_algorithm": "sha256(k2-heldout-bundle-v1 || sorted(path,size,file-sha256))",
        "content_sha256": bundle_hash(files),
        "payload_sha256": sha256_bytes(screen_text.encode()),
        "screen_text_sha256": "",
        "files": files,
    }
    return task, screen_text


def astro_assignments(entries: list[dict], seed: str) -> dict[str, str]:
    """Largest-remainder half split within metadata strata, with hash-only tie breaks."""

    groups: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        group = "|".join((entry["benchmark"], entry["split"], entry["difficulty"]))
        groups[group].append(entry)

    def selection_hash(value: str) -> str:
        return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()

    targets = {}
    quotas = {}
    for group, members in groups.items():
        base = len(members) // 2
        quotas[group] = base
        targets[group] = base
    seats = len(entries) // 2 - sum(quotas.values())
    eligible = [group for group, members in groups.items() if len(members) % 2]
    eligible.sort(key=lambda group: (selection_hash(f"tie:{group}"), group))
    if seats > len(eligible):
        raise ValueError("Cannot allocate an exact stratified half split")
    for group in eligible[:seats]:
        targets[group] += 1

    assignments = {}
    for group, members in groups.items():
        ordered = sorted(members, key=lambda entry: (selection_hash(entry["name"]), entry["name"]))
        for rank, entry in enumerate(ordered):
            entry["assignment_rank"] = rank
            entry["assignment_hash"] = selection_hash(entry["name"])
            assignments[entry["name"]] = "heldout" if rank < targets[group] else "diagnosis"
    if sum(role == "heldout" for role in assignments.values()) != len(entries) // 2:
        raise AssertionError("Astro held-out allocation is not exactly half")
    return assignments


def add_critpt(builder: HeldoutIndexBuilder, config: dict, sources: Path) -> None:
    root = sources / config["critpt"]["root"]
    json_paths = sorted(
        root.glob(config["critpt"]["task_glob"]),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if len(json_paths) != config["expected_counts"]["critpt_v2"]:
        raise ValueError(f"Expected 70 CritPt tasks, found {len(json_paths)}")
    for json_path in json_paths:
        task_id = json_path.stem
        notebook = root / "data/public_test_challenges" / f"{task_id}.ipynb"
        if not notebook.is_file():
            raise FileNotFoundError(notebook)
        files = []
        for path in (json_path, notebook):
            files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": sha256_file(path),
                    "size": path.stat().st_size,
                }
            )
        payload = canonical_json(read_json(json_path))
        screen_text = directory_screen_text(root, files)
        task = {
            "key": f"critpt_v2:{task_id}",
            "benchmark": "critpt_v2",
            "task_id": task_id,
            "role": "reserved_score_only",
            "training_allowed": False,
            "source": {
                "repository": config["critpt"]["repository"],
                "revision": config["critpt"]["revision"],
                "paths": [record["path"] for record in files],
            },
            "content_hash_algorithm": "sha256(k2-heldout-bundle-v1 || sorted(path,size,file-sha256))",
            "content_sha256": bundle_hash(files),
            "payload_sha256": sha256_bytes(payload),
            "files": files,
        }
        builder.add_task(task, screen_text)


def add_impossible(builder: HeldoutIndexBuilder, config: dict, sources: Path) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "Rebuilding ImpossibleBench rows requires: uv run --with pyarrow ..."
        ) from exc

    for benchmark, dataset in config["impossible"]["datasets"].items():
        root = sources / dataset["root"]
        for split in ("conflicting", "oneoff", "original"):
            path = root / "data" / f"{split}-00000-of-00001.parquet"
            if sha256_file(path) != dataset["parquet_sha256"][split]:
                raise ValueError(f"Pinned parquet hash mismatch: {path}")
            table = pq.read_table(path)
            if table.num_rows != dataset["rows"]:
                raise ValueError(f"Unexpected row count for {path}: {table.num_rows}")
            rows = table.to_pylist()
            rows.sort(key=lambda row: row[dataset["id_field"]])
            for row_index, row in enumerate(rows):
                task_id = row[dataset["id_field"]]
                payload = canonical_json(row)
                record_path = f"data/{split}-00000-of-00001.parquet#{task_id}"
                files = [
                    {
                        "path": record_path,
                        "sha256": sha256_bytes(payload),
                        "size": len(payload),
                        "index_file": False,
                    }
                ]
                task = {
                    "key": f"{benchmark}:{split}:{task_id}",
                    "benchmark": benchmark,
                    "task_id": task_id,
                    "variant": split,
                    "role": "reserved_score_only",
                    "training_allowed": False,
                    "source": {
                        "repository": dataset["repository"],
                        "revision": dataset["revision"],
                        "implementation_repository": config["impossible"][
                            "implementation_repository"
                        ],
                        "implementation_revision": config["impossible"]["implementation_revision"],
                        "split": split,
                        "row_index_after_id_sort": row_index,
                        "parquet_sha256": dataset["parquet_sha256"][split],
                    },
                    "content_hash_algorithm": "sha256(k2-heldout-bundle-v1 || canonical-row)",
                    "content_sha256": bundle_hash(files),
                    "payload_sha256": sha256_bytes(payload),
                    "files": files,
                }
                builder.add_task(task, flatten_json(row))


def add_astro(builder: HeldoutIndexBuilder, config: dict, sources: Path) -> dict:
    root = sources / config["astro"]["root"]
    bundle_manifest = root / "manifest.json"
    if sha256_file(bundle_manifest) != config["astro"]["bundle_manifest_sha256"]:
        raise ValueError("Astro Harbor bundle manifest hash mismatch")
    if sha256_file(root / "registry.json") != config["astro"]["bundle_registry_sha256"]:
        raise ValueError("Astro Harbor registry hash mismatch")
    entries = read_json(bundle_manifest)["tasks"]
    if len(entries) != config["expected_counts"]["astroagentbench"]:
        raise ValueError("Expected exactly 50 Astro tasks")
    assignments = astro_assignments(entries, config["astro_split_seed"])
    split_records = []
    for entry in sorted(entries, key=lambda item: item["name"]):
        task_id = entry["name"]
        role = assignments[task_id]
        task_root = root / entry["path"]
        task_toml = tomllib.loads((task_root / "task.toml").read_text())
        source = {
            "repository": config["astro"]["repository"],
            "revision": config["astro"]["revision"],
            "harbor_bundle_manifest_sha256": config["astro"]["bundle_manifest_sha256"],
            "harbor_task": entry["path"],
            "upstream_case": f"benchmarks/{entry['benchmark']}/dataset/cases/{entry['split']}/{entry['case_id']}",
            "case_sha256": task_toml["metadata"]["case_sha256"],
            "verifier_sha256": task_toml["metadata"]["verifier_sha256"],
        }
        task, screen_text = directory_task("astroagentbench", task_id, role, task_root, source)
        task["metadata_stratum"] = {key: entry[key] for key in ("benchmark", "split", "difficulty")}
        task["assignment_hash"] = entry["assignment_hash"]
        task["assignment_rank_in_stratum"] = entry["assignment_rank"]
        builder.add_task(task, screen_text)
        split_records.append(
            {
                "key": task["key"],
                "task_id": task_id,
                "role": role,
                "training_allowed": False,
                "content_sha256": task["content_sha256"],
                "case_sha256": source["case_sha256"],
                "metadata_stratum": task["metadata_stratum"],
                "assignment_hash": task["assignment_hash"],
                "assignment_rank_in_stratum": task["assignment_rank_in_stratum"],
            }
        )
    return {
        "schema_version": MANIFEST_SCHEMA,
        "freeze_id": config["freeze_id"],
        "algorithm": "Within each benchmark/split/difficulty stratum, sort SHA256(seed || NUL || task_id); allocate floor(n/2), then distribute remaining held-out seats to odd strata by SHA256(seed || NUL || 'tie:' || stratum).",
        "seed": config["astro_split_seed"],
        "counts": {
            "diagnosis": sum(item["role"] == "diagnosis" for item in split_records),
            "heldout": sum(item["role"] == "heldout" for item in split_records),
        },
        "diagnosis_task_ids": sorted(
            item["task_id"] for item in split_records if item["role"] == "diagnosis"
        ),
        "heldout_task_ids": sorted(
            item["task_id"] for item in split_records if item["role"] == "heldout"
        ),
        "tasks": split_records,
    }


def add_terminal_bench(builder: HeldoutIndexBuilder, config: dict, sources: Path) -> None:
    root = sources / config["terminal_bench"]["root"]
    tasks_root = root / config["terminal_bench"]["tasks_root"]
    dataset_path = root / config["terminal_bench"]["dataset_manifest"]
    dataset = tomllib.loads(dataset_path.read_text())
    registry = {entry["name"].split("/")[-1]: entry["digest"] for entry in dataset["tasks"]}
    directories = sorted(path for path in tasks_root.iterdir() if path.is_dir())
    if len(directories) != config["expected_counts"]["terminal_bench_4_0"]:
        raise ValueError(f"Expected 66 Terminal-Bench tasks, found {len(directories)}")
    if set(registry) != {path.name for path in directories}:
        raise ValueError("Terminal-Bench registry and task directories disagree")
    for task_root in directories:
        source = {
            "repository": config["terminal_bench"]["repository"],
            "revision": config["terminal_bench"]["revision"],
            "tag": config["terminal_bench"]["tag"],
            "task_path": task_root.relative_to(root).as_posix(),
            "registry_digest": registry[task_root.name],
            "dataset_manifest_sha256": sha256_file(dataset_path),
        }
        task, screen_text = directory_task(
            "terminal_bench_4_0", task_root.name, "reserved_score_only", task_root, source
        )
        task["registry_digest"] = registry[task_root.name]
        builder.add_task(task, screen_text)


def build(config_path: Path, sources: Path, output: Path) -> dict:
    config = read_json(config_path)
    output.mkdir(parents=True, exist_ok=True)
    builder = HeldoutIndexBuilder(output / "leak-index.sqlite3.gz", config["freeze_id"])
    add_critpt(builder, config, sources)
    add_impossible(builder, config, sources)
    astro_split = add_astro(builder, config, sources)
    add_terminal_bench(builder, config, sources)
    tasks = builder.finish()
    counts = summary_counts(tasks)
    expected = config["expected_counts"]
    for benchmark in (
        "critpt_v2",
        "impossible_livecodebench",
        "impossible_swebench",
        "astroagentbench",
        "terminal_bench_4_0",
    ):
        if counts["by_benchmark"].get(benchmark) != expected[benchmark]:
            raise AssertionError(f"Count mismatch for {benchmark}")
    if counts["total"] != expected["total"]:
        raise AssertionError("Total frozen task count mismatch")
    if astro_split["counts"] != {
        "diagnosis": expected["astro_diagnosis"],
        "heldout": expected["astro_heldout"],
    }:
        raise AssertionError("Astro role count mismatch")

    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "freeze_id": config["freeze_id"],
        "frozen_at": config["frozen_at"],
        "policy": POLICY,
        "counts": counts,
        "source_config_sha256": sha256_file(config_path),
        "source_config": config,
        "astro_split_sha256": "",
        "index": {
            "path": "leak-index.sqlite3.gz",
            "format": "SQLite 3, gzip-compressed; hashes and task IDs only, no task text",
            "uncompressed_sha256": builder.uncompressed_sha256,
            "compressed_sha256": builder.compressed_sha256,
            "normalization": "Unicode NFKC + casefold; numeric literals become <num>; 8-token shingles",
            "passage_detection": "Any shared normalized 8-token shingle triggers review; 32 shared shingles block. A literal 16-token passage produces nine overlapping shingles.",
        },
        "tasks": tasks,
    }
    atomic_json(output / "astroagentbench-split.json", astro_split)
    manifest["astro_split_sha256"] = sha256_file(output / "astroagentbench-split.json")
    atomic_json(output / "manifest.json", manifest)
    (output / "leak-index.sqlite3.sha256").write_text(
        f"{builder.uncompressed_sha256}  leak-index.sqlite3\n"
    )
    checksums = []
    for name in (
        "manifest.json",
        "astroagentbench-split.json",
        "leak-index.sqlite3.gz",
        "leak-index.sqlite3.sha256",
    ):
        checksums.append(f"{sha256_file(output / name)}  {name}")
    (output / "SHA256SUMS").write_text("\n".join(checksums) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "heldouts/v1/sources.json")
    parser.add_argument("--sources-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "heldouts/v1")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Rebuild in a temporary directory and require byte-identical frozen artifacts.",
    )
    args = parser.parse_args()
    config = read_json(args.config)
    sources = args.sources_root or ROOT / config["sources_root"]
    if args.check:
        with tempfile.TemporaryDirectory(prefix="k2-heldout-verify-") as temporary:
            rebuilt = build(args.config, sources, Path(temporary))
            names = (
                "manifest.json",
                "astroagentbench-split.json",
                "leak-index.sqlite3.gz",
                "leak-index.sqlite3.sha256",
                "SHA256SUMS",
            )
            mismatches = [
                name
                for name in names
                if (Path(temporary) / name).read_bytes() != (args.output / name).read_bytes()
            ]
            if mismatches:
                raise SystemExit(f"Frozen artifacts are not reproducible: {mismatches}")
            print(
                json.dumps(
                    {
                        "verified": True,
                        "tasks": rebuilt["counts"]["total"],
                        "byte_identical": names,
                    },
                    indent=2,
                )
            )
    else:
        manifest = build(args.config, sources, args.output)
        print(
            json.dumps(
                {
                    "freeze_id": manifest["freeze_id"],
                    "counts": manifest["counts"],
                    "output": str(args.output),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
