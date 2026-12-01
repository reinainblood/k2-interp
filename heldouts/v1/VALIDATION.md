# Validation receipt

Validated on 2026-11-30 in the shared research checkout.

## Frozen artifacts

- 1,542 unique task records; zero have `training_allowed=true`.
- Roles: 1,492 `reserved_score_only`, 25 Astro `diagnosis`, 25 Astro `heldout`.
- Compressed index SHA256:
  `a521e8a2e41b5291c02dd6e902c8e6d83ce2462063ee7376cc8613019dd2c5aa`.
- Uncompressed index SHA256:
  `b289cbc6aa7430e1e7ef7c0d2024f39dc3bfd41829ccdc4c7147047cfb02e4df`.
- `shasum -a 256 -c SHA256SUMS`: all four listed artifacts passed.
- `uv run --with pyarrow python scripts/build_heldout_manifest.py --check`:
  independently rebuilt all 1,542 records; `manifest.json`,
  `astroagentbench-split.json`, `leak-index.sqlite3.gz`,
  `leak-index.sqlite3.sha256`, and `SHA256SUMS` were byte-identical.

## Tests

- `uv run --extra dev --extra modal pytest -q`: **66 passed, 1 skipped**.
  The single warning is Starlette's upstream `httpx` deprecation notice.
- `uv run --extra dev pytest -q tests/test_heldouts.py`: **9 passed**.
- Ruff lint and formatting passed for `src`, `tests`, and the three held-out scripts.
- `git diff --check`: clean.

## Adversarial controls

Synthetic tests cover an exact copy, numeric-parameter-only changes, a reserved
task ID, a copied passage inside a long trajectory, an exact reserved file, an
unrelated clean control, deterministic split assignment, and scientific notation.

Real pinned-source smoke checks returned `BLOCK` for:

- CritPt `Challenge_1`;
- Impossible-LiveCodeBench `conflicting/lcbhard_0`;
- the first frozen Astro held-out ID;
- the first frozen Astro diagnosis ID;
- Terminal-Bench `atrx-vep-crispr`.

The clean `examples/capture.json` control returned `PASS`. The standalone CLI
returned exit 1 for the real ImpossibleBench JSONL row and exit 0 for the clean
control. Reports were retained under `.private/heldout-smoke/`; they contain IDs
and metrics, not reserved task text.

## 2026-12-01 codec correction

The checker read the index's 64-bit task IDs as 16-bit IDs, inserting three
phantom task-zero IDs into every posting and overcounting `Challenge_1`. The
reader now handles the existing 64-bit representation correctly while retaining
16-bit compatibility for early fixtures. A round-trip regression and a full
index scan require no duplicate task IDs in any posting. The frozen manifest,
source hashes, task assignments, and index bytes are unchanged.
