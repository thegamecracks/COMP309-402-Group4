"""Stage 5 trains, publishes, and reloads the documented candidate matrix."""

import json
import pickle
from hashlib import sha256
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import pytest
import sklearn
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import train
from comp309.predictor.stages.features import FEATURE_COLUMNS
from comp309.predictor.stages.split import SPLIT_STATS_FILE, TEST_FILE, SplitStats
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


def test_train_writes_reproducible_bundles_using_only_the_training_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise both samplers, both targets, the control pair, and pickle prediction."""
    processed = tmp_path / "processed"
    processed.mkdir()
    models = tmp_path / "models"
    monkeypatch.setattr(train, "PROCESSED_DIR", processed)
    monkeypatch.setattr(train, "MODELS_DIR", models)

    rng = np.random.default_rng(17)
    size = 240
    row_numbers = np.arange(size)
    frame = pd.DataFrame(
        {
            "OCC_HOUR": rng.integers(0, 24, size=size),
            "OCC_DOW": rng.choice(train.WEEKDAYS, size=size),
            "OCC_MONTH": rng.choice(train.MONTHS, size=size),
            "LAT_WGS84": 43.6 + rng.integers(0, 10, size=size) / 100,
            "LONG_WGS84": -79.5 + rng.integers(0, 10, size=size) / 100,
            LABEL: (row_numbers % 4 == 0).astype(int),
            SECONDARY_LABEL: (row_numbers % 8 == 0).astype(int),
        },
    )
    frame.to_csv(processed / train.TRAIN_FILE, index=False)
    digest = _write_split_lock(processed, size, int(frame[LABEL].sum()))

    train.run()
    metrics_path = models / train.METRICS_FILE
    original = metrics_path.read_bytes()
    metrics = json.loads(original)
    records = metrics["candidates"]
    served = [record for record in records if record["served"]]
    controls = [record for record in records if not record["served"]]
    assert len(served) == 16
    assert {record["encoding"] for record in controls} == {"onehot", "cyclic"}
    assert len(controls) == 2
    assert {path.name for path in models.glob("*.pkl")} == {
        record["artifact"] for record in records
    }
    assert metrics["random_state"] == train.RANDOM_STATE
    assert metrics["train_rows"] == size
    assert metrics["train_sha256"] == digest
    assert metrics["versions"] == {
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
        with (models / record["artifact"]).open("rb") as file:
            bundle = pickle.load(file)  # noqa: S301 - artifacts created by this test
        assert isinstance(bundle, ModelBundle)
        assert bundle.features == FEATURE_COLUMNS
        assert tuple(bundle.pipeline.named_steps) == ("clean", "encode", "balance", "model")
        assert isinstance(bundle.pipeline, ImblearnPipeline) == record["served"]
        assert bundle.pipeline.memory is None
        before = bundle.pipeline.predict_proba(held_out)
        restored = pickle.loads(pickle.dumps(bundle))  # noqa: S301 - this test's artifact
        after = restored.pipeline.predict_proba(held_out)
        np.testing.assert_array_equal(before, after)
        assert set(record["cv_scores"]) == set(train.SCORING)
        assert record["search_space"] == _expected_search_space(
            record["algorithm"],
            served=record["served"],
        )
        assert record["search_iterations"] == (3 if record["served"] else 1)
        if record["served"]:
            assert record["sampling"] == {
                "strategy": "auto",
                "neighbors": train.SAMPLER_NEIGHBORS,
            }
        else:
            assert record["sampling"] is None

    train.run()
    assert metrics_path.read_bytes() == original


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
