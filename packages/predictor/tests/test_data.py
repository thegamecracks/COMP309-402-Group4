"""The snapshot loader's root-relative contract."""

from pathlib import Path

import pytest
from comp309.predictor.data import load_raw, raw_dir


def test_raw_dir_requires_the_repository_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail outside the repository root, where relative data paths would resolve elsewhere."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="repository root"):
        raw_dir()


def test_load_raw_rejects_a_raw_dir_without_the_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Name the missing snapshot instead of returning an empty or wrong frame."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(RuntimeError, match="no snapshot"):
        load_raw()
