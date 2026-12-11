"""Stage 5 trains, publishes, and reloads the documented candidate matrix."""

import logging
import pickle
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import pytest
import sklearn
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import SPLIT_STATS_FILE, TEST_FILE, SplitStats
from comp309.predictor.metrics import METRICS_FILE, Metrics
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import train
from comp309.predictor.stages.features import FEATURE_COLUMNS
from imblearn.pipeline import Pipeline as ImblearnPipeline


def _write_split_lock(processed: Path, rows: int, positive: int) -> str:
    """Write a lock for the synthetic training file and return its digest."""
    digest = sha256((processed / train.TRAIN_FILE).read_bytes()).hexdigest()
    stats = SplitStats(
        method="StratifiedShuffleSplit",
        n_splits=1,
        random_state=train.RANDOM_STATE,
        stratify_columns=(LABEL,),
        train_fraction=1.0,
        test_fraction=0.0,
        rows=rows,
        train_rows=rows,
        test_rows=0,
        train_labels={"vru_positive": positive, "vru_rate": positive / rows},
        test_labels={"vru_positive": 0, "vru_rate": 0.0},
        sha256={train.TRAIN_FILE: digest, TEST_FILE: "0" * 64},
    )
    (processed / SPLIT_STATS_FILE).write_text(
        stats.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return digest


def _expected_search_space(
    algorithm: str,
    *,
    served: bool,
) -> dict[str, list[float] | list[int]]:
    """Return the documented grid for one algorithm, or a single control value."""
    if algorithm == "decision_tree":
        return {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [50, 100, 200]}
    return {"model__C": [0.1, 1.0, 10.0] if served else [1.0]}


TRAIN_ROWS = 240
"""Few enough to fit in seconds, enough for both samplers and both labels."""


def _train_small_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, str]:
    """Write a synthetic training split and its lock; return the models dir and digest."""
    processed = tmp_path / "processed"
    processed.mkdir()
    models = tmp_path / "models"
    monkeypatch.setattr(train, "PROCESSED_DIR", processed)
    monkeypatch.setattr(train, "MODELS_DIR", models)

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
    frame.to_csv(processed / train.TRAIN_FILE, index=False)
    digest = _write_split_lock(processed, TRAIN_ROWS, int(frame[LABEL].sum()))
    return models, digest


@dataclass(frozen=True)
class Trained:
    """Two module-wide ``train.run()`` calls, the first one's records, and both metrics files."""

    root: Path
    models: Path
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
    stay off the default run.
    """
    root = tmp_path_factory.mktemp("train")
    with pytest.MonkeyPatch.context() as patch:
        models, digest = _train_small_frame(root, patch)
        patch.setattr(train, "N_JOBS", 1)
        workers = train.N_JOBS
        with recording(train.log) as records:
            train.run()
        first_metrics = (models / METRICS_FILE).read_bytes()
        train.run()
        second_metrics = (models / METRICS_FILE).read_bytes()
    return Trained(
        root,
        models,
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
    """Exercise both samplers, both targets, the control pair, and pickle prediction."""
    models = trained.models

    metrics = Metrics.model_validate_json(trained.first_metrics)
    records = metrics.candidates
    served = [record for record in records if not record.control]
    controls = [record for record in records if record.control]
    assert len(served) == 16
    assert {record.encoding for record in controls} == {"onehot", "cyclic"}
    assert len(controls) == 2
    assert {path.name for path in models.glob("*.pkl")} == {record.artifact for record in records}
    assert metrics.random_state == train.RANDOM_STATE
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
        assert isinstance(bundle.pipeline, ImblearnPipeline) == (not record.control)
        assert bundle.pipeline.memory is None
        before = bundle.pipeline.predict_proba(held_out)
        restored = pickle.loads(pickle.dumps(bundle))  # noqa: S301 - this test's artifact
        after = restored.pipeline.predict_proba(held_out)
        np.testing.assert_array_equal(before, after)
        assert set(record.cv_scores.model_dump()) == set(train.SCORING)
        assert record.search_space == _expected_search_space(
            record.algorithm,
            served=not record.control,
        )
        assert record.search_iterations == (3 if not record.control else 1)
        if not record.control:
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
    scores = {record.id: record.cv_scores for record in metrics.candidates}
    assert messages[0] == (
        f"train: reading {trained.root / 'processed' / train.TRAIN_FILE}, "
        f"sha256 {trained.digest[:12]} (matches the lock)"
    )
    assert messages[1] == "train: 74 snap nodes, 2+ collisions each"

    dispatch = messages[2]
    assert dispatch.startswith(
        f"train: fitting {len(scores)} candidates on {trained.workers} workers: ",
    )
    assert sorted(dispatch.partition("workers: ")[2].split(", ")) == sorted(scores)
    assert sorted(messages[3:-1]) == sorted(
        f"train: finished {name} "
        f"(average precision {record.average_precision:.3f}, f1 {record.f1:.3f})"
        for name, record in scores.items()
    )
    assert re.fullmatch(
        rf"train: fitted {len(scores)} candidates in \d+\.\ds; bundles and {METRICS_FILE} "
        rf"under {re.escape(str(trained.models))}/",
        messages[-1],
    )


def test_train_refuses_a_training_file_that_does_not_match_the_split_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale training file must not publish metrics under the locked digest."""
    processed = tmp_path / "processed"
    processed.mkdir()
    monkeypatch.setattr(train, "PROCESSED_DIR", processed)
    (processed / train.TRAIN_FILE).write_text("stale\n", encoding="utf-8")
    _write_split_lock(processed, rows=1, positive=0)
    (processed / train.TRAIN_FILE).write_text("changed after the lock\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not match the digest"):
        train.run()
