"""Stage 4 preserves label proportions and locks the partition."""

import json
import logging
import re

import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import SPLIT_STATS_FILE, TEST_FILE, TRAIN_FILE, SplitStats
from comp309.predictor.stages import features, split
from comp309.predictor.stages.clean import CLEAN_FILE, NATURAL_KEY
from comp309.predictor.stages.features import FEATURE_COLUMNS, FEATURES_FILE
from conftest import Repo

DOCUMENTED_RANDOM_STATE = 42
"""ADR 0004 §Decision, written out rather than imported.

Naming the seed here rather than asserting against `RANDOM_STATE` is the point:
an edited constant would edit the expectation with it, and the partition
assertions cannot catch a reseed that lands on the same class counts.
"""

DOCUMENTED_METHOD = "StratifiedShuffleSplit"
"""`dataset.md` §3.8 and ADR 0004 fix the splitter, not only its seed."""


def _prepare_features(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """Run a 50-row frame through stage 3 and return it."""
    monkeypatch.setattr(features, "PROCESSED_DIR", repo.processed)
    repo.processed.mkdir()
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
    frame.to_csv(repo.processed / CLEAN_FILE, index=False)
    features.run()
    return frame


def _split_small_frame(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """Run the 50-row frame through stages 3 and 4 and return it."""
    frame = _prepare_features(repo, monkeypatch)
    split.run(processed_dir=repo.processed)
    return frame


def test_a_first_run_reports_the_split_and_publishes_both_partitions(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Show the parameters being locked, the digests being locked, and each publish."""
    _prepare_features(repo, monkeypatch)
    caplog.clear()

    with caplog.at_level(logging.DEBUG, logger="comp309.predictor.stages.split"):
        split.run(processed_dir=repo.processed)

    lock = repo.processed / SPLIT_STATS_FILE
    stats = SplitStats.model_validate_json(lock.read_text(encoding="utf-8"))
    digests = ", ".join(f"{name} {digest[:12]}" for name, digest in stats.sha256.items())
    assert caplog.messages[:6] == [
        f"split: reading {repo.processed / FEATURES_FILE}",
        "split: 90% train / 10% test, stratified on VRU, random_state 42",
        f"split: sha256 {digests}",
        f"split: wrote {lock}",
        f"split: published {repo.processed / TRAIN_FILE}",
        f"split: published {repo.processed / TEST_FILE}",
    ]
    assert re.fullmatch(
        rf"split: 45 train rows, 5 test rows; {re.escape(str(lock))} in \d+\.\ds",
        caplog.messages[6],
    )


def test_a_rerun_reports_the_lock_as_verified_and_keeps_the_partitions(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Tell a run that adopted an intact split apart from one that wrote a new one."""
    _split_small_frame(repo, monkeypatch)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="comp309.predictor.stages.split"):
        split.run(processed_dir=repo.processed)

    assert caplog.messages[:4] == [
        f"split: reading {repo.processed / FEATURES_FILE}",
        f"split: verified the lock in {repo.processed / SPLIT_STATS_FILE}",
        f"split: kept {repo.processed / TRAIN_FILE}, which already matches the lock",
        f"split: kept {repo.processed / TEST_FILE}, which already matches the lock",
    ]


def test_split_preserves_strata_and_locks_membership(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Carry both labels through a reproducible, disjoint split stratified on VRU."""
    frame = _split_small_frame(repo, monkeypatch)
    train_path, test_path = repo.processed / TRAIN_FILE, repo.processed / TEST_FILE
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    assert set(train[NATURAL_KEY]).isdisjoint(test[NATURAL_KEY])
    assert set(train[NATURAL_KEY]) | set(test[NATURAL_KEY]) == set(frame[NATURAL_KEY])
    assert train.groupby(LABEL).size().tolist() == [36, 9]
    assert test.groupby(LABEL).size().tolist() == [4, 1]
    labels = [LABEL, SECONDARY_LABEL]
    actual = pd.concat([train, test]).set_index(NATURAL_KEY).sort_index()[labels]
    expected = frame.set_index(NATURAL_KEY).sort_index()[labels]
    pd.testing.assert_frame_equal(actual, expected)

    stats = SplitStats.model_validate_json(
        (repo.processed / SPLIT_STATS_FILE).read_text(encoding="utf-8"),
    )
    assert stats.method == DOCUMENTED_METHOD
    assert stats.random_state == DOCUMENTED_RANDOM_STATE
    assert (stats.train_fraction, stats.test_fraction) == (0.9, 0.1)
    assert (stats.train_labels.vru_positive, stats.test_labels.vru_positive) == (9, 1)
    assert (stats.train_labels.vru_rate, stats.test_labels.vru_rate) == (0.2, 0.2)
    original_train, original_test = train_path.read_bytes(), test_path.read_bytes()
    train_path.unlink()
    split.run(processed_dir=repo.processed)
    assert train_path.read_bytes() == original_train
    assert test_path.read_bytes() == original_test

    frame.iloc[::-1].to_csv(repo.processed / FEATURES_FILE, index=False)
    with pytest.raises(RuntimeError, match="differs from the locked split"):
        split.run(processed_dir=repo.processed)
    assert test_path.read_bytes() == original_test


def test_split_refuses_a_partition_that_no_longer_matches_the_lock(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edited held-out file fails a rerun instead of passing on its manifest alone."""
    _split_small_frame(repo, monkeypatch)
    test_path = repo.processed / TEST_FILE
    tampered = test_path.read_bytes() + b"\n"
    test_path.write_bytes(tampered)

    with pytest.raises(RuntimeError, match="does not match the digest locked"):
        split.run(processed_dir=repo.processed)
    assert test_path.read_bytes() == tampered


def test_split_refuses_a_lock_it_cannot_verify(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lock written by an older schema is named, not trusted or silently replaced."""
    _split_small_frame(repo, monkeypatch)
    lock = repo.processed / SPLIT_STATS_FILE
    document = json.loads(lock.read_text(encoding="utf-8"))
    del document["rows"]
    lock.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(RuntimeError, match="not a split stats document"):
        split.run(processed_dir=repo.processed)


def test_split_refuses_partitions_that_have_no_lock_beside_them(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partition nobody recorded cannot be verified, so it is not adopted as the split."""
    _split_small_frame(repo, monkeypatch)
    (repo.processed / SPLIT_STATS_FILE).unlink()

    with pytest.raises(RuntimeError, match="no split stats"):
        split.run(processed_dir=repo.processed)
    assert (repo.processed / TEST_FILE).exists()
    assert not (repo.processed / SPLIT_STATS_FILE).exists()


def test_split_rejects_case_insensitive_duplicates(repo: Repo) -> None:
    """Fail before publication when the source repeats a natural key."""
    repo.processed.mkdir()
    frame = pd.DataFrame({column: [0, 0] for column in (*FEATURE_COLUMNS, LABEL, SECONDARY_LABEL)})
    frame[NATURAL_KEY] = ["GO-1", "go-1"]
    frame.to_csv(repo.processed / FEATURES_FILE, index=False)

    with pytest.raises(ValueError, match=f"one nonempty {NATURAL_KEY}"):
        split.run(processed_dir=repo.processed)
    assert not (repo.processed / TEST_FILE).exists()
