"""Stage 5 trains, publishes, and reloads the documented candidate matrix."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import train
from comp309.predictor.stages.features import FEATURE_COLUMNS
from imblearn.pipeline import Pipeline as ImblearnPipeline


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
        if record["served"]:
            assert record["sampling"] == {
                "strategy": "auto",
                "neighbors": train.SAMPLER_NEIGHBORS,
            }
        else:
            assert record["sampling"] is None

    train.run()
    assert metrics_path.read_bytes() == original
