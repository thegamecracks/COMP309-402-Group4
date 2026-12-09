"""Stage 4 preserves class proportions within years and locks the partition."""

import json
from pathlib import Path

import pandas as pd
import pytest
from comp309.predictor.label import LABEL
from comp309.predictor.stages import split
from comp309.predictor.stages.clean import NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE, YEAR_COLUMN


def test_split_preserves_strata_and_locks_membership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Split each year and label proportionally, with reproducible and disjoint artifacts."""
    monkeypatch.setattr(split, "PROCESSED_DIR", tmp_path)
    rows = [
        {
            **dict(zip(FEATURE_COLUMNS, (12, "Monday", "January", 43.7, -79.4), strict=True)),
            NATURAL_KEY: f"GO-{year}-{label}-{index}",
            YEAR_COLUMN: year,
            LABEL: label,
        }
        for year in (2019, 2020, 2021)
        for label, count in ((0, 40), (1, 10))
        for index in range(count)
    ]
    frame = pd.DataFrame(rows)
    source = tmp_path / FEATURES_FILE
    frame.to_csv(source, index=False)

    split.run()
    train_path, test_path = tmp_path / split.TRAIN_FILE, tmp_path / split.TEST_FILE
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    assert set(train[NATURAL_KEY]).isdisjoint(test[NATURAL_KEY])
    assert set(train[NATURAL_KEY]) | set(test[NATURAL_KEY]) == set(frame[NATURAL_KEY])
    assert train.groupby([YEAR_COLUMN, LABEL]).size().tolist() == [32, 8] * 3
    assert test.groupby([YEAR_COLUMN, LABEL]).size().tolist() == [8, 2] * 3

    metadata = json.loads((tmp_path / split.SPLIT_METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["random_state"] == split.RANDOM_STATE
    assert (metadata["train_fraction"], metadata["test_fraction"]) == (0.8, 0.2)
    original_train, original_test = train_path.read_bytes(), test_path.read_bytes()
    train_path.unlink()
    split.run()
    assert train_path.read_bytes() == original_train
    assert test_path.read_bytes() == original_test

    frame.iloc[::-1].to_csv(source, index=False)
    with pytest.raises(RuntimeError, match="differs from the locked split"):
        split.run()
    assert test_path.read_bytes() == original_test


def test_split_rejects_case_insensitive_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail before publication when the source repeats a natural key."""
    monkeypatch.setattr(split, "PROCESSED_DIR", tmp_path)
    frame = pd.DataFrame({column: [0, 0] for column in (*FEATURE_COLUMNS, YEAR_COLUMN, LABEL)})
    frame[NATURAL_KEY] = ["GO-1", "go-1"]
    frame.to_csv(tmp_path / FEATURES_FILE, index=False)

    with pytest.raises(ValueError, match=f"one nonempty {NATURAL_KEY}"):
        split.run()
    assert not (tmp_path / split.TEST_FILE).exists()
