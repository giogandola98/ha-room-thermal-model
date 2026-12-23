#!/usr/bin/env python3
"""Check the translations of the integration (spec §3.7, Global Constraints).

``strings.json`` and ``translations/{en,it,fr,de}.json`` must have identical key sets,
and every string must use the same ``{placeholders}`` as in ``strings.json``.

Usage: ``python scripts/check_translations.py [FOLDER]`` (default: the integration's
folder). Exit status 0 when everything matches, 1 otherwise (problems on stdout).
Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

LANGUAGES = ("en", "it", "fr", "de")
DEFAULT_FOLDER = Path(__file__).resolve().parents[1] / "custom_components" / "room_thermal_model"
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def flatten(doc: Any, prefix: str = "") -> dict[str, str]:
    """``{"a.b.c": "text"}`` for every string leaf (non-string leaves as their JSON)."""
    out: dict[str, str] = {}
    if isinstance(doc, dict):
        for key, value in doc.items():
            out.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    else:
        out[prefix] = doc if isinstance(doc, str) else json.dumps(doc)
    return out


def placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


def check(folder: Path) -> list[str]:
    """Problems found (empty = all good)."""
    problems: list[str] = []
    try:
        base = flatten(json.loads((folder / "strings.json").read_text(encoding="utf-8")))
    except (OSError, ValueError) as err:
        return [f"strings.json: cannot read: {err}"]
    for lang in LANGUAGES:
        name = f"{lang}.json"
        try:
            doc = flatten(json.loads((folder / "translations" / name).read_text(encoding="utf-8")))
        except (OSError, ValueError) as err:
            problems.append(f"{name}: cannot read: {err}")
            continue
        problems += [f"{name}: missing key {k}" for k in sorted(base.keys() - doc.keys())]
        problems += [f"{name}: extra key {k}" for k in sorted(doc.keys() - base.keys())]
        for key in sorted(base.keys() & doc.keys()):
            want, got = placeholders(base[key]), placeholders(doc[key])
            if want != got:
                problems.append(
                    f"{name}: placeholder mismatch in {key}: "
                    f"expected {sorted(want)}, found {sorted(got)}"
                )
    return problems


def main(argv: list[str]) -> int:
    folder = Path(argv[1]) if len(argv) > 1 else DEFAULT_FOLDER
    problems = check(folder)
    for problem in problems:
        print(problem)
    if not problems:
        print(f"translations OK ({', '.join(LANGUAGES)})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
