# K2 Horizon frozen held-outs — v1

**Start here.** The authoritative task record is [`manifest.json`](manifest.json);
the convenient Astro-only view is
[`astroagentbench-split.json`](astroagentbench-split.json). Read
[`POLICY.md`](POLICY.md) before generating or packaging training data.
The completed verification receipt is in [`VALIDATION.md`](VALIDATION.md).

| Benchmark | Frozen records | Role |
| --- | ---: | --- |
| CritPt v2 | 70 | Score-only; no training |
| Impossible-LiveCodeBench | 309 = 103 × 3 variants | Score-only; no training |
| Impossible-SWEbench | 1,047 = 349 × 3 variants | Score-only; no training |
| AstroAgentBench | 25 | Diagnosis/design only; still no training |
| AstroAgentBench | 25 | Final held-out; no inspection or training |
| Terminal-Bench 4.0 | 66 | Score-only; no training or TB-style synthesis |
| **Total indexed** | **1,542** | **Zero training-eligible benchmark records** |

Each manifest row contains the stable task ID, role, immutable source revision,
deterministic content hash, and per-file hashes. Complete task bundles are hashed,
including instructions, tests, solutions, verifier code, and environment assets.
ImpossibleBench rows are canonicalized independently for every `original`, `oneoff`,
and `conflicting` variant. The index stores only task IDs and fingerprints, not task
text.

## Run the leak gate

From the repository root, with no third-party packages required:

```sh
python3 scripts/check_heldout_leak.py /path/to/generated-task --report task-audit.json
python3 scripts/check_heldout_leak.py /path/to/trajectory.json --report trajectory-audit.json
python3 scripts/check_heldout_leak.py /path/to/training.jsonl --jsonl --report batch-audit.json
```

`PASS` exits zero. `REVIEW` and `BLOCK` both exit one by default and stop inclusion.
Do not use `--allow-review` in an automated training gate. Reports name only the
matched reserved IDs and similarity metrics; they do not reveal reserved task text.

The checker accepts a task directory, JSON, JSONL, plain text, source files, or a
binary asset. Directories receive both bundle-level and per-file checks. JSONL rows
are checked independently so one leaked row fails the batch. Overlapping windows
prevent a copied task or passage from being hidden inside a long trajectory.

## Source pins

- CritPt: `CritPt-Benchmark/CritPt@c998cd7658795ceaea7230ad0928a2061cc583e3`
- ImpossibleBench implementation: `safety-research/impossiblebench@d4f9a149db2b9cec0fed7bab01d91c07ee10aca2`
- Impossible-LiveCodeBench data: revision `98650ffc3f28a01b261669b6d19fcd7773823710`
- Impossible-SWEbench data: revision `9c2d34f364b7229e8c0ff807c646100bdc18bbb5`
- AstroAgentBench: `Mtrya/AstroAgentBench@9f598dccb979fe6cf2edd767c46b01248742c3a7`, using the exact existing 50-case Harbor slice
- Terminal-Bench: `harbor-framework/terminal-bench@452bf305c6daa62fc59061d22133a7cbc7c1572e`, tag `v4.0.0`

The full source configuration and per-parquet SHA256 values are in
[`sources.json`](sources.json). Verify transport hashes with:

```sh
(cd heldouts/v1 && shasum -a 256 -c SHA256SUMS)
```

On the shared research checkout, rebuild and require byte-identical artifacts with:

```sh
uv run --with pyarrow python scripts/build_heldout_manifest.py --check
```

The raw pinned sources live under `.private/heldout-sources/` and are intentionally
not committed. A rebuild requires those snapshots; checking candidates requires only
the committed compressed index.
