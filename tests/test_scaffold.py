"""Smoke tests proving the scaffold is importable and wired correctly."""

import regressor


def test_package_imports() -> None:
    assert regressor.__version__ == "0.1.0"
