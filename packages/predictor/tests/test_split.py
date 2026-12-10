"""Stage 4 preserves label proportions and locks the partition."""

import json
import logging
import re
from pathlib import Path

import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.stages import features, split
from comp309.predictor.stages.clean import CLEAN_FILE, NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE
from pydantic import ValidationError

DOCUMENTED_RANDOM_STATE = 42
"""ADR 0004 §Decision, written out rather than imported.

Naming the seed here rather than asserting against `RANDOM_STATE` is the point:
an edited constant would edit the expectation with it, and the partition
assertions cannot catch a reseed that lands on the same class counts.
"""

DOCUMENTED_METHOD = "StratifiedShuffleSplit"
"""`dataset.md` §3.8 and ADR 0004 fix the splitter, not only its seed."""


def _prepare_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[pd.DataFrame, Path]:
    """Run a 50-row frame through stage 3 and return it with its matrix path."""
    monkeypatch.setattr(features, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(split, "PROCESSED_DIR", tmp_path)
    rows = [
        {
            **dict(zip(FEATURE_COLUMNS, (12, "Monday", "January", 43.7, -79.4), strict=True)),
            NATURAL_KEY: f"GO-{label}-{index}",
            LABEL: label,
            SECONDARY_LABEL: int(label == 1 and index % 2 == 0),
        }
        for label, count in ((0, 40), (1, 10))
        for index in range(count)
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(tmp_path / CLEAN_FILE, index=False)
    features.run()
    return frame, tmp_path / FEATURES_FILE


def _split_small_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[pd.DataFrame, Path]:
    """Run the 50-row frame through stages 3 and 4 and return it with its matrix path."""
    frame, source = _prepare_features(tmp_path, monkeypatch)
    split.run()
    return frame, source


def test_a_first_run_reports_the_split_and_publishes_both_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Show the parameters being locked, the digests being locked, and each publish."""
    _prepare_features(tmp_path, monkeypatch)
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="comp309.predictor.stages.split"):
        split.run()

    lock = tmp_path / split.SPLIT_STATS_FILE
    stats = split.SplitStats.model_validate_json(lock.read_text(encoding="utf-8"))
    digests = ", ".join(f"{name} {digest[:12]}" for name, digest in stats.sha256.items())
    assert caplog.messages[:6] == [
        f"split: reading {tmp_path / FEATURES_FILE}",
        "split: 90% train / 10% test, stratified on VRU, random_state 42",
        f"split: sha256 {digests}",
        f"split: wrote {lock}",
        f"split: published {tmp_path / split.TRAIN_FILE}",
        f"split: published {tmp_path / split.TEST_FILE}",
    ]
    assert re.fullmatch(
        rf"split: 45 train rows, 5 test rows; {re.escape(str(lock))} in \d+\.\ds",
        caplog.messages[6],
    )


def test_a_rerun_reports_the_lock_as_verified_and_keeps_the_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tell a run that adopted an intact split apart from one that wrote a new one."""
    _split_small_frame(tmp_path, monkeypatch)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.split"):
        split.run()

    assert caplog.messages[:4] == [
        f"split: reading {tmp_path / FEATURES_FILE}",
        f"split: verified the lock in {tmp_path / split.SPLIT_STATS_FILE}",
        f"split: kept {tmp_path / split.TRAIN_FILE}, which already matches the lock",
        f"split: kept {tmp_path / split.TEST_FILE}, which already matches the lock",
    ]


def test_split_preserves_strata_and_locks_membership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carry both labels through a reproducible, disjoint split stratified on VRU."""
    frame, source = _split_small_frame(tmp_path, monkeypatch)
    train_path, test_path = tmp_path / split.TRAIN_FILE, tmp_path / split.TEST_FILE
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    assert set(train[NATURAL_KEY]).isdisjoint(test[NATURAL_KEY])
    assert set(train[NATURAL_KEY]) | set(test[NATURAL_KEY]) == set(frame[NATURAL_KEY])
    assert train.groupby(LABEL).size().tolist() == [36, 9]
    assert test.groupby(LABEL).size().tolist() == [4, 1]
    labels = [LABEL, SECONDARY_LABEL]
    actual = pd.concat([train, test]).set_index(NATURAL_KEY).sort_index()[labels]
    expected = frame.set_index(NATURAL_KEY).sort_index()[labels]
    pd.testing.assert_frame_equal(actual, expected)

    stats = split.SplitStats.model_validate_json(
        (tmp_path / split.SPLIT_STATS_FILE).read_text(encoding="utf-8"),
    )
    assert stats.method == DOCUMENTED_METHOD
    assert stats.random_state == DOCUMENTED_RANDOM_STATE
    assert (stats.train_fraction, stats.test_fraction) == (0.9, 0.1)
    assert (stats.train_labels.vru_positive, stats.test_labels.vru_positive) == (9, 1)
    assert (stats.train_labels.vru_rate, stats.test_labels.vru_rate) == (0.2, 0.2)
    original_train, original_test = train_path.read_bytes(), test_path.read_bytes()
    train_path.unlink()
    split.run()
    assert train_path.read_bytes() == original_train
    assert test_path.read_bytes() == original_test

    frame.iloc[::-1].to_csv(source, index=False)
    with pytest.raises(RuntimeError, match="differs from the locked split"):
        split.run()
    assert test_path.read_bytes() == original_test


def test_split_refuses_a_partition_that_no_longer_matches_the_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edited held-out file fails a rerun instead of passing on its manifest alone."""
    _split_small_frame(tmp_path, monkeypatch)
    test_path = tmp_path / split.TEST_FILE
    tampered = test_path.read_bytes() + b"\n"
    test_path.write_bytes(tampered)

    with pytest.raises(RuntimeError, match="does not match the locked split"):
        split.run()
    assert test_path.read_bytes() == tampered


def test_split_stats_reject_a_document_that_disagrees_with_itself() -> None:
    """A lock whose counts, fractions, or digests do not add up cannot verify a partition."""
    document = {
        "method": "StratifiedShuffleSplit",
        "n_splits": 1,
        "random_state": 42,
        "stratify_columns": [LABEL],
        "train_fraction": 0.9,
        "test_fraction": 0.1,
        "rows": 50,
        "train_rows": 45,
        "test_rows": 5,
        "train_labels": {"vru_positive": 9, "vru_rate": 0.2},
        "test_labels": {"vru_positive": 1, "vru_rate": 0.2},
        "sha256": dict.fromkeys(split.PARTITION_FILES, "0" * 64),
    }

    assert split.SplitStats.model_validate(document).rows == 50
    with pytest.raises(ValidationError, match="is not 1"):
        split.SplitStats.model_validate(document | {"test_fraction": 0.2})
    with pytest.raises(ValidationError, match="is not 50 rows"):
        split.SplitStats.model_validate(document | {"train_rows": 44})
    with pytest.raises(ValidationError, match="not the partitions"):
        split.SplitStats.model_validate(document | {"sha256": {}})
    with pytest.raises(ValidationError, match=r"is not 0\.5"):
        split.SplitStats.model_validate(
            document | {"train_labels": {"vru_positive": 9, "vru_rate": 0.5}},
        )
    with pytest.raises(ValidationError, match="not the 90% the split promises"):
        split.SplitStats.model_validate(
            document
            | {
                "train_labels": {"vru_positive": 5, "vru_rate": 0.111111},
                "test_labels": {"vru_positive": 5, "vru_rate": 1.0},
            },
        )


def test_split_refuses_a_lock_it_cannot_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock written by an older schema is named, not trusted or silently replaced."""
    _split_small_frame(tmp_path, monkeypatch)
    lock = tmp_path / split.SPLIT_STATS_FILE
    document = json.loads(lock.read_text(encoding="utf-8"))
    del document["rows"]
    lock.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(RuntimeError, match="not a split stats document"):
        split.run()


def test_split_refuses_partitions_that_have_no_lock_beside_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partition nobody recorded cannot be verified, so it is not adopted as the split."""
    _split_small_frame(tmp_path, monkeypatch)
    (tmp_path / split.SPLIT_STATS_FILE).unlink()

    with pytest.raises(RuntimeError, match="no split stats"):
        split.run()
    assert (tmp_path / split.TEST_FILE).exists()
    assert not (tmp_path / split.SPLIT_STATS_FILE).exists()


def test_split_rejects_case_insensitive_duplicates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail before publication when the source repeats a natural key."""
    monkeypatch.setattr(split, "PROCESSED_DIR", tmp_path)
    frame = pd.DataFrame({column: [0, 0] for column in (*FEATURE_COLUMNS, LABEL, SECONDARY_LABEL)})
    frame[NATURAL_KEY] = ["GO-1", "go-1"]
    frame.to_csv(tmp_path / FEATURES_FILE, index=False)

    with pytest.raises(ValueError, match=f"one nonempty {NATURAL_KEY}"):
        split.run()
    assert not (tmp_path / split.TEST_FILE).exists()
