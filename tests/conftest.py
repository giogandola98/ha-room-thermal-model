"""Options shared by all test packages (must live in a root conftest to be registered)."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--update-baseline",
        action="store_true",
        default=False,
        help="rewrite tests/model/baseline_v05.json instead of comparing with it",
    )
