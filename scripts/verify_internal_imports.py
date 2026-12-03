#!/usr/bin/env python3
"""
Lightweight smoke check: ensure internal relative-import targets exist.

This intentionally avoids importing the full node (which may require heavyweight
deps like torch) and instead statically verifies that files referenced by
relative imports are present in the repository.
"""

from __future__ import annotations

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def check_internal_imports(root: Path) -> tuple[int, list[str]]:
    missing: list[str] = []
    checked = 0
    files = sorted(file for directory in ("nodes", "utils") for file in (root / directory).rglob("*.py"))

    for py_file in files:
        relative_file = py_file.relative_to(root)
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except (OSError, UnicodeError, SyntaxError) as error:
            missing.append(f"{relative_file}: failed to parse: {type(error).__name__}: {error}")
            continue

        package = ".".join(("repository", *relative_file.parts[:-1]))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue

            relative_name = "." * node.level + (node.module or "")
            checked += 1
            try:
                target_name = resolve_name(relative_name, package)
            except ImportError:
                missing.append(f"{relative_file}: import '{relative_name}' escapes the repository package")
                continue

            target = root.joinpath(*target_name.split(".")[1:])
            if not (target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()):
                missing.append(f"{relative_file}: import '{relative_name}' missing module '{target.relative_to(root)}'")

    return checked, missing


def main() -> int:
    checked, missing = check_internal_imports(REPO_ROOT)
    if missing:
        sys.stderr.write("Internal import check failed:\n")
        for line in missing:
            sys.stderr.write(f"- {line}\n")
        return 2

    print(f"OK: checked {checked} internal relative imports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

