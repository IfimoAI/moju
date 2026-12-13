"""README Installation profiles must list every optional extra in pyproject.toml."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _extras_from_pyproject() -> set[str]:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    # Collect top-level keys under [project.optional-dependencies]
    m = re.search(
        r"\[project\.optional-dependencies\]\n(.*?)(?:\n\[|\Z)",
        text,
        flags=re.S,
    )
    assert m is not None, "missing [project.optional-dependencies]"
    block = m.group(1)
    return set(re.findall(r"(?m)^([A-Za-z0-9_-]+)\s*=", block))


def _extras_from_readme_table() -> set[str]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    # Table rows: | `extra` | ... |  (skip the bare-install row)
    section = re.search(
        r"## Installation profiles\n+(.*?)(?:\n## |\Z)",
        text,
        flags=re.S,
    )
    assert section is not None, "missing ## Installation profiles in README.md"
    body = section.group(1)
    found = set(re.findall(r"(?m)^\|\s*`([A-Za-z0-9_-]+)`\s*\|", body))
    return found


def test_readme_lists_every_optional_extra():
    defined = _extras_from_pyproject()
    documented = _extras_from_readme_table()
    missing = sorted(defined - documented)
    assert not missing, (
        "README Installation profiles table is missing extras defined in "
        f"pyproject.toml: {missing}. Documented={sorted(documented)}; "
        f"defined={sorted(defined)}."
    )
