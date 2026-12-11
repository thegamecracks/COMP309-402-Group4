"""The split lock refuses a partition or a proposal it does not describe."""

import json
from hashlib import sha256
from pathlib import Path

import pytest
from comp309.predictor.artifacts import SPLIT_STATS_FILE, TEST_FILE, TRAIN_FILE
from comp309.predictor.label import LABEL
from comp309.predictor.lock import (
    LockedPartition,
    LockError,
    SplitStats,
    require,
    verify,
)

TRAIN_BYTES = b"OCC_HOUR,VRU\n12,0\n"
TEST_BYTES = b"OCC_HOUR,VRU\n3,1\n"


def _stats() -> SplitStats:
    """Build a lock whose counts, fractions, and digests all reconcile."""
    return SplitStats(
        method="StratifiedShuffleSplit",
        n_splits=1,
        random_state=42,
        stratify_columns=(LABEL,),
        train_fraction=0.5,
        test_fraction=0.5,
        rows=20,
        train_rows=10,
        test_rows=10,
        train_labels={"vru_positive": 5, "vru_rate": 0.5},
        test_labels={"vru_positive": 5, "vru_rate": 0.5},
        sha256={
            TRAIN_FILE: sha256(TRAIN_BYTES).hexdigest(),
            TEST_FILE: sha256(TEST_BYTES).hexdigest(),
        },
    )


def _write_lock(directory: Path, document: dict[str, object]) -> None:
    """Write ``document`` as the lock in ``directory``."""
    (directory / SPLIT_STATS_FILE).write_text(json.dumps(document), encoding="utf-8")


def test_verify_returns_the_stats_and_digest_the_lock_records(tmp_path: Path) -> None:
    """A partition that matches the lock yields the document and its recorded digest."""
    stats = _stats()
    _write_lock(tmp_path, json.loads(stats.model_dump_json()))
    (tmp_path / TRAIN_FILE).write_bytes(TRAIN_BYTES)

    assert verify(TRAIN_FILE, tmp_path) == LockedPartition(
        stats=stats,
        path=tmp_path / TRAIN_FILE,
        sha256=stats.sha256[TRAIN_FILE],
    )


def test_verify_refuses_a_missing_lock(tmp_path: Path) -> None:
    """A partition nobody recorded cannot be verified, so the lock is named as missing."""
    (tmp_path / TRAIN_FILE).write_bytes(TRAIN_BYTES)

    with pytest.raises(LockError, match=r"is missing.*split"):
        verify(TRAIN_FILE, tmp_path)


def test_verify_refuses_a_missing_partition(tmp_path: Path) -> None:
    """A lock with no partition beside it names the file and the stage that rebuilds it."""
    _write_lock(tmp_path, json.loads(_stats().model_dump_json()))

    with pytest.raises(LockError, match=r"is missing.*split"):
        verify(TRAIN_FILE, tmp_path)


def test_verify_refuses_an_unreadable_lock(tmp_path: Path) -> None:
    """A lock written by an older schema is named, not trusted or silently replaced."""
    document = json.loads(_stats().model_dump_json())
    del document["rows"]
    _write_lock(tmp_path, document)
    (tmp_path / TRAIN_FILE).write_bytes(TRAIN_BYTES)

    with pytest.raises(LockError, match="not a split stats document"):
        verify(TRAIN_FILE, tmp_path)


def test_verify_refuses_a_partition_that_no_longer_matches(tmp_path: Path) -> None:
    """An edited partition fails instead of passing on its manifest alone."""
    _write_lock(tmp_path, json.loads(_stats().model_dump_json()))
    (tmp_path / TRAIN_FILE).write_bytes(TRAIN_BYTES + b"\n")

    with pytest.raises(LockError, match="does not match the digest locked"):
        verify(TRAIN_FILE, tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        {"test_fraction": 0.2},
        {"train_rows": 9},
        {"train_rows": 12, "test_rows": 8},
        {"sha256": {}},
        {"train_labels": {"vru_positive": 5, "vru_rate": 0.6}},
        {"train_labels": {"vru_positive": 11, "vru_rate": 0.5}},
        {
            "train_labels": {"vru_positive": 2, "vru_rate": 0.2},
            "test_labels": {"vru_positive": 8, "vru_rate": 0.8},
        },
    ],
    ids=[
        "fractions",
        "row-counts",
        "row-fractions",
        "digest-names",
        "label-rate",
        "positives-over-rows",
        "label-share",
    ],
)
def test_verify_refuses_a_lock_that_disagrees_with_itself(
    tmp_path: Path,
    change: dict[str, object],
) -> None:
    """A lock whose counts, fractions, or digests do not add up cannot verify a partition."""
    document = json.loads(_stats().model_dump_json())
    document.update(change)
    _write_lock(tmp_path, document)
    (tmp_path / TRAIN_FILE).write_bytes(TRAIN_BYTES)

    with pytest.raises(LockError, match="not a split stats document"):
        verify(TRAIN_FILE, tmp_path)


def test_require_accepts_the_split_the_lock_describes(tmp_path: Path) -> None:
    """A proposed split identical to the lock needs no repair."""
    stats = _stats()
    _write_lock(tmp_path, json.loads(stats.model_dump_json()))

    require(stats, tmp_path)


def test_require_refuses_a_split_the_lock_does_not_describe(tmp_path: Path) -> None:
    """A changed parameter fails a rerun instead of silently keeping the old split."""
    stats = _stats()
    _write_lock(tmp_path, json.loads(stats.model_dump_json()))

    with pytest.raises(LockError, match="differs from the locked split"):
        require(stats.model_copy(update={"random_state": 7}), tmp_path)
