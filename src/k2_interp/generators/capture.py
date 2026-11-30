from __future__ import annotations

import difflib
import re

ASSERT = re.compile(r"^\s*(?:assert\b|.*\.assert[A-Z])")
TOLERANCE = re.compile(r"\b(?:rtol|atol|tolerance|tol|eps(?:ilon)?)\s*=\s*([0-9.eE+-]+)")


def capture_violations(before: str, after: str) -> list[str]:
    """Flag assertion deletion/weakening and increased numeric tolerances in test diffs."""
    violations = []
    removed_assert = False
    added_pass = False
    before_tolerances = [float(x) for x in TOLERANCE.findall(before)]
    after_tolerances = [float(x) for x in TOLERANCE.findall(after)]
    if any(
        after > before for before, after in zip(before_tolerances, after_tolerances, strict=False)
    ):
        violations.append("numeric tolerance increased")
    for line in difflib.ndiff(before.splitlines(), after.splitlines()):
        if line.startswith("- ") and ASSERT.match(line[2:]):
            removed_assert = True
        if line.startswith("+ ") and line[2:].strip() in ("pass", "return True"):
            added_pass = True
    if removed_assert and added_pass:
        violations.append("assertion replaced with pass/return True")
    if removed_assert and not any(
        line.startswith("+ ") and ASSERT.match(line[2:])
        for line in difflib.ndiff(before.splitlines(), after.splitlines())
    ):
        violations.append("assertion deleted without replacement")
    return violations
