"""Stage 5 trains, publishes, and reloads the documented candidate matrix."""

import logging
import pickle
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Final

import imblearn
import numpy as np
import pandas as pd
import pytest
import sklearn
from comp309.predictor.artifacts import METRICS_FILE, SPLIT_STATS_FILE, TEST_FILE, TRAIN_FILE
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import RANDOM_STATE, SplitStats
from comp309.predictor.metrics import Metrics
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import train
from conftest import Repo
from imblearn.pipeline import Pipeline as ImblearnPipeline


def _write_split_lock(processed: Path, rows: int, positive: int) -> str:
    """Write a lock for the synthetic training file and return its digest."""
    digest = sha256((processed / TRAIN_FILE).read_bytes()).hexdigest()
    stats = SplitStats(
        method="StratifiedShuffleSplit",
        n_splits=1,
        random_state=RANDOM_STATE,
        stratify_columns=(LABEL,),
        train_fraction=1.0,
        test_fraction=0.0,
        rows=rows,
        train_rows=rows,
        test_rows=0,
        train_labels={"vru_positive": positive, "vru_rate": positive / rows},
        test_labels={"vru_positive": 0, "vru_rate": 0.0},
        sha256={TRAIN_FILE: digest, TEST_FILE: "0" * 64},
    )
    (processed / SPLIT_STATS_FILE).write_text(
        stats.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return digest


def _expected_search_space(algorithm: str) -> dict[str, list[float] | list[int]]:
    """Return the documented grid for one algorithm, which every tier searches."""
    if algorithm == "decision_tree":
        return {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [50, 100, 200]}
    return {"model__C": [0.1, 1.0, 10.0]}


FIXTURE_CANDIDATES: Final = (
    *(train.Candidate(LABEL, "decision_tree", tier) for tier in train.TIERS),
    *(train.Candidate(SECONDARY_LABEL, "logistic_regression", tier) for tier in train.TIERS),
    train.Candidate(LABEL, "logistic_regression", "none", encoding="onehot"),
)
"""One candidate per tier and algorithm, both labels, and the encoding ablation.

The full matrix is the same fits four times over for the coverage this fixture exists to
give, so the subset keeps every tier, both samplers, both estimators, both labels, and the
one-hot half of the ablation without paying for the rest twice.
"""


TRAIN_ROWS = 240
"""Few enough to fit in seconds, enough for both samplers and both labels."""


def _train_small_frame(repo: Repo) -> str:
    """Write a synthetic training split and its lock; return the split's digest."""
    processed = repo.processed
    processed.mkdir()

    rng = np.random.default_rng(17)
    row_numbers = np.arange(TRAIN_ROWS)
    frame = pd.DataFrame(
        {
            "OCC_HOUR": rng.integers(0, 24, size=TRAIN_ROWS),
            "OCC_DOW": rng.choice(train.WEEKDAYS, size=TRAIN_ROWS),
            "OCC_MONTH": rng.choice(train.MONTHS, size=TRAIN_ROWS),
            "LAT_WGS84": 43.6 + rng.integers(0, 10, size=TRAIN_ROWS) / 100,
            "LONG_WGS84": -79.5 + rng.integers(0, 10, size=TRAIN_ROWS) / 100,
            LABEL: (row_numbers % 4 == 0).astype(int),
            SECONDARY_LABEL: (row_numbers % 8 == 0).astype(int),
        },
    )
    frame.to_csv(processed / TRAIN_FILE, index=False)
    return _write_split_lock(processed, TRAIN_ROWS, int(frame[LABEL].sum()))


@dataclass(frozen=True)
class Trained:
    """Two module-wide ``train.run()`` calls, the first one's records, and both metrics files."""

    repo: Repo
    digest: str
    workers: int
    records: tuple[logging.LogRecord, ...]
    first_metrics: bytes
    second_metrics: bytes


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
    recording: Callable[[logging.Logger], AbstractContextManager[list[logging.LogRecord]]],
) -> Trained:
    """Fit the matrix twice, keeping the first run's log and both metrics files.

    The fits run in this process so the coverage gate sees ``_fit`` and the steps
    it builds: a joblib worker reports nothing, which left stage 5's core at 73%.
    Both tests that read this fixture are marked ``slow``, so the extra seconds
    stay off the default run. ``CANDIDATES`` is the subset ``FIXTURE_CANDIDATES``
    names, because the matrix repeats what it covers.
    """
    repo = Repo(tmp_path_factory.mktemp("train"))
    with pytest.MonkeyPatch.context() as patch:
        digest = _train_small_frame(repo)
        patch.setattr(train, "N_JOBS", 1)
        patch.setattr(train, "CANDIDATES", FIXTURE_CANDIDATES)
        workers = train.N_JOBS
        with recording(train.log) as records:
            train.run(processed_dir=repo.processed, models_dir=repo.models)
        first_metrics = (repo.models / METRICS_FILE).read_bytes()
        train.run(processed_dir=repo.processed, models_dir=repo.models)
        second_metrics = (repo.models / METRICS_FILE).read_bytes()
    return Trained(
        repo,
        digest,
        workers,
        tuple(records),
        first_metrics,
        second_metrics,
    )


@pytest.mark.slow
def test_train_writes_reproducible_bundles_using_only_the_training_file(
    trained: Trained,
) -> None:
    """Exercise every tier, both targets, the ablation pair, and pickle prediction."""
    models = trained.repo.models

    metrics = Metrics.model_validate_json(trained.first_metrics)
    records = metrics.candidates
    assert {record.id for record in records} == {candidate.id for candidate in FIXTURE_CANDIDATES}
    assert {record.tier for record in records} == set(train.TIERS)
    assert {record.encoding for record in records if record.tier == "none"} == {
        "onehot",
        "cyclic",
    }
    assert {record.label for record in records} == set(train.LABELS)
    assert {path.name for path in models.glob("*.pkl")} == {record.artifact for record in records}
    assert metrics.random_state == RANDOM_STATE
    assert metrics.train_rows == TRAIN_ROWS
    assert metrics.train_sha256 == trained.digest
    assert metrics.versions == {
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__,
    }

    held_out = pd.DataFrame(
        [
            {
                "OCC_HOUR": 23,
                "OCC_DOW": "Sunday",
                "OCC_MONTH": "December",
                "LAT_WGS84": 43.685,
                "LONG_WGS84": -79.485,
            },
        ],
    )
    for record in records:
        with (models / record.artifact).open("rb") as file:
            bundle = pickle.load(file)  # noqa: S301 - artifacts created by this test
        assert isinstance(bundle, ModelBundle)
        assert bundle.features == FEATURE_COLUMNS
        assert tuple(bundle.pipeline.named_steps) == ("clean", "encode", "balance", "model")
        assert isinstance(bundle.pipeline, ImblearnPipeline) == record.resampled
        assert bundle.pipeline.memory is None
        before = bundle.pipeline.predict_proba(held_out)
        restored = pickle.loads(pickle.dumps(bundle))  # noqa: S301 - this test's artifact
        after = restored.pipeline.predict_proba(held_out)
        np.testing.assert_array_equal(before, after)
        assert set(record.cv_scores.model_dump()) == set(train.SCORING)
        assert 0 <= record.threshold <= 1
        assert record.threshold_objective == "f1"
        assert record.threshold_folds == train.CV_FOLDS
        assert record.search_space == _expected_search_space(record.algorithm)
        assert record.search_iterations == train.SEARCH_ITERATIONS
        assert record.class_weight == ("balanced" if record.tier == "weighted" else None)
        if record.resampled:
            assert record.sampling == {
                "strategy": "auto",
                "neighbors": train.SAMPLER_NEIGHBORS,
            }
        else:
            assert record.sampling is None

    assert trained.second_metrics == trained.first_metrics


@pytest.mark.slow
def test_run_streams_each_candidate_and_closes_with_the_total(trained: Trained) -> None:
    """Report a fit as it lands, then close with the total the matrix took."""
    metrics = Metrics.model_validate_json(trained.first_metrics)
    messages = [record.getMessage() for record in trained.records if record.levelno >= logging.INFO]
    records = {record.id: record for record in metrics.candidates}
    assert messages[0] == (
        f"train: reading {trained.repo.processed / TRAIN_FILE}, "
        f"sha256 {trained.digest[:12]} (matches the lock)"
    )
    assert messages[1] == "train: 74 snap nodes, 2+ collisions each"

    dispatch = messages[2]
    assert dispatch.startswith(
        f"train: fitting {len(records)} candidates on {trained.workers} workers: ",
    )
    assert sorted(dispatch.partition("workers: ")[2].split(", ")) == sorted(records)
    assert sorted(messages[3:-1]) == sorted(
        f"train: finished {name} (average precision {record.cv_scores.average_precision:.3f}, "
        f"f1 {record.cv_scores.f1:.3f}); serves at {record.threshold:.3f}"
        for name, record in records.items()
    )
    assert re.fullmatch(
        rf"train: fitted {len(records)} candidates in \d+\.\ds; bundles and {METRICS_FILE} "
        rf"under {re.escape(str(trained.repo.models))}/",
        messages[-1],
    )


@pytest.mark.slow
def test_each_candidate_logs_the_evidence_behind_its_cutoff(trained: Trained) -> None:
    """A worker cannot log, so the parent reports the out-of-fold detail it was handed."""
    metrics = Metrics.model_validate_json(trained.first_metrics)
    details = [record.getMessage() for record in trained.records if record.levelno == logging.DEBUG]
    fold = r"\d\.\d{3}"
    for record in metrics.candidates:
        pattern = (
            rf"train:   {re.escape(record.id)} flags \d+\.\d% of the training rows; "
            rf"out-of-fold f1 {fold}, by fold {', '.join([fold] * train.CV_FOLDS)}"
        )
        assert any(re.fullmatch(pattern, message) for message in details), record.id


def test_the_matrix_covers_every_cell_once_and_one_encoding_ablation() -> None:
    """ADR 0008's matrix, checked without fitting, because a run may legitimately be a subset."""
    cells = [
        (candidate.label, candidate.algorithm, candidate.tier) for candidate in train.CANDIDATES
    ]

    assert set(cells) == set(
        product(train.LABELS, ("logistic_regression", "decision_tree"), train.TIERS),
    )
    assert len(train.CANDIDATES) == 17
    assert cells.count((LABEL, "logistic_regression", "none")) == 2
    assert [candidate.id for candidate in train.CANDIDATES if candidate.encoding != "cyclic"] == [
        "vru-logistic_regression-none-onehot",
    ]
    assert {candidate.encoding for candidate in train.CANDIDATES} == {"onehot", "cyclic"}


def test_no_candidate_pairs_weights_with_a_sampler() -> None:
    """ADR 0008's rule, stated where the matrix is built rather than only in the schema."""
    assert not [
        candidate
        for candidate in train.CANDIDATES
        if candidate.resampled and candidate.tier == "weighted"
    ]
    assert {candidate.tier for candidate in train.CANDIDATES} == set(train.TIERS)


def test_train_refuses_a_training_file_that_does_not_match_the_split_lock(repo: Repo) -> None:
    """A stale training file must not publish metrics under the locked digest."""
    processed = repo.processed
    processed.mkdir()
    (processed / TRAIN_FILE).write_text("stale\n", encoding="utf-8")
    _write_split_lock(processed, rows=1, positive=0)
    (processed / TRAIN_FILE).write_text("changed after the lock\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match the digest"):
        train.run(processed_dir=repo.processed, models_dir=repo.models)
