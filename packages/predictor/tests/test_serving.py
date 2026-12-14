"""The serving seam: what makes a directory under ``models/`` servable."""

import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
from comp309.predictor.artifacts import MANIFEST_FILE, MODELS_DIR, TEST_ROWS_FILE
from comp309.predictor.evaluation import (
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
)
from comp309.predictor.metrics import Algorithm, Encoding, Tier, candidate_id
from comp309.predictor.model import Bounds, CategoryValue, ModelBundle
from comp309.predictor.rows import SampleRow, TestRows
from comp309.predictor.serving import (
    Registry,
    RegistryError,
    ServedModel,
    load_registry,
    validate_row,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

FEATURES = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH", "LAT_WGS84", "LONG_WGS84")
CATEGORIES: dict[str, tuple[CategoryValue, ...]] = {
    "OCC_HOUR": (0, 1),
    "OCC_DOW": ("Monday", "Tuesday"),
    "OCC_MONTH": ("January",),
}
BOUNDS = {"LAT_WGS84": (43.5, 43.7), "LONG_WGS84": (-79.6, -79.4)}
NODES = ((43.6, -79.5), (43.65, -79.45))
CANDIDATE = "vru-logistic_regression-smote"


def _training_rows() -> pd.DataFrame:
    """Rows whose label is the hour, so a fitted model separates them predictably."""
    hours = [0] * 10 + [1] * 10
    return pd.DataFrame(
        {
            "OCC_HOUR": hours,
            "OCC_DOW": ["Monday"] * 20,
            "OCC_MONTH": ["January"] * 20,
            "LAT_WGS84": [43.6] * 20,
            "LONG_WGS84": [-79.5] * 20,
        },
    )


def _bundle(*, bounds: dict[str, Bounds] | None = None) -> ModelBundle:
    """Fit a tiny bundle that accepts the five inputs and scores hour 1 above hour 0."""
    rows = _training_rows()
    pipeline = Pipeline(
        [
            (
                "encode",
                ColumnTransformer(
                    [
                        ("time", OrdinalEncoder(), ["OCC_DOW", "OCC_MONTH"]),
                        ("hour", StandardScaler(), ["OCC_HOUR"]),
                        ("coordinates", StandardScaler(), ["LAT_WGS84", "LONG_WGS84"]),
                    ],
                ),
            ),
            ("model", LogisticRegression()),
        ],
    ).fit(rows, rows["OCC_HOUR"])
    return ModelBundle(
        pipeline=pipeline,
        features=FEATURES,
        categories=CATEGORIES,
        bounds=bounds or BOUNDS,
        nodes=NODES,
    )


def _factors(candidate: str) -> tuple[Algorithm, Tier, Encoding]:
    """Split an id into the algorithm, tier, and encoding ``candidate_id`` wrote into it."""
    _, algorithm, tier, *rest = candidate.split("-")
    return (
        cast("Algorithm", algorithm),
        cast("Tier", tier),
        cast("Encoding", rest[0] if rest else "cyclic"),
    )


def _manifest(ids: Sequence[str] | None = None, *, label: str = "VRU") -> Manifest:
    """Build a valid manifest naming ``ids``, all scored the same so the ranking holds."""
    ids = (
        (candidate_id(label, "logistic_regression", "smote", encoding="cyclic"),)
        if ids is None
        else ids
    )
    return Manifest(
        test=LockedTest(
            rows=20,
            sha256="a" * 64,
            labels={label: LabelSummary(positives=10, rate=0.5)},
        ),
        models=tuple(
            ManifestModel(
                id=candidate,
                label=label,
                algorithm=_factors(candidate)[0],
                tier=_factors(candidate)[1],
                encoding=_factors(candidate)[2],
                threshold=0.2,
                metrics=ModelMetrics(
                    precision=0.5,
                    recall=0.5,
                    f1=0.5,
                    average_precision=0.5,
                    average_precision_ci=Interval(low=0.4, high=0.6),
                    roc_auc=0.7,
                ),
            )
            for candidate in ids
        ),
    )


def _rows(manifest: Manifest, *, sha256: str | None = None) -> TestRows:
    """Build the one-row sample a servable directory carries."""
    test = manifest.test
    if sha256 is not None:
        test = LockedTest(rows=test.rows, sha256=sha256, labels=test.labels)
    return TestRows(
        test=test,
        seed=42,
        sampled=1,
        rows=(
            SampleRow(
                index=0,
                OCC_HOUR=1,
                OCC_DOW="Monday",
                OCC_MONTH="January",
                LAT_WGS84=43.6,
                LONG_WGS84=-79.5,
                VRU=True,
                BICYCLE=False,
            ),
        ),
    )


def _publish(
    directory: Path,
    *,
    ids: Sequence[str] = (CANDIDATE,),
    manifest: Manifest | None = None,
    bundles: Mapping[str, ModelBundle] | None = None,
    rows: TestRows | None = None,
) -> None:
    """Write a manifest, one pickle per id, and the rows, so ``load_registry`` has a directory."""
    published = bundles or {name: _bundle() for name in ids}
    for name, bundle in published.items():
        with (directory / f"{name}.pkl").open("wb") as handle:
            pickle.dump(bundle, handle)
    manifest = manifest or _manifest(ids)
    (directory / MANIFEST_FILE).write_text(manifest.model_dump_json())
    (directory / TEST_ROWS_FILE).write_text((rows or _rows(manifest)).model_dump_json())


def test_registry_pairs_each_candidate_with_its_bundle(tmp_path: Path) -> None:
    """A caller gets the manifest row and the fitted pipeline from one lookup."""
    _publish(tmp_path)

    registry = load_registry(tmp_path)

    assert isinstance(registry, Registry)
    assert [model.id for model in registry.models] == [CANDIDATE]
    served = registry.get(CANDIDATE)
    assert isinstance(served, ServedModel)
    assert served.label == "VRU"
    assert registry.features == FEATURES
    assert registry.nodes == NODES
    assert registry.get("no-such-candidate") is None


def test_registry_scores_a_row_through_the_fitted_pipeline(tmp_path: Path) -> None:
    """The positive class's probability comes from the bundle, in the bundle's feature order."""
    _publish(tmp_path)
    registry = load_registry(tmp_path)
    assert registry is not None
    model = registry.models[0]
    row = {
        "LONG_WGS84": -79.5,
        "LAT_WGS84": 43.6,
        "OCC_MONTH": "January",
        "OCC_DOW": "Monday",
        "OCC_HOUR": 1,
    }

    positive = model.probability(row)
    negative = model.probability({**row, "OCC_HOUR": 0})

    assert 0.0 <= negative < 0.5 < positive <= 1.0


def test_validation_accepts_a_row_inside_every_rule() -> None:
    """A row the bundle was trained to score needs no correction."""
    row = {
        "OCC_HOUR": 0,
        "OCC_DOW": "Tuesday",
        "OCC_MONTH": "January",
        "LAT_WGS84": 43.5,
        "LONG_WGS84": -79.4,
    }

    assert validate_row(_bundle(), row) == {}


def test_validation_reports_each_missing_field_by_name() -> None:
    """A caller learns every field it omitted, not just the first one."""
    errors = validate_row(_bundle(), {"OCC_HOUR": 0})

    assert errors == {
        "OCC_DOW": "required",
        "OCC_MONTH": "required",
        "LAT_WGS84": "required",
        "LONG_WGS84": "required",
    }


def test_validation_names_the_categories_the_encoder_was_fitted_on() -> None:
    """An unknown category is refused with the accepted values, not a generic message."""
    row = {
        "OCC_HOUR": 0,
        "OCC_DOW": "Funday",
        "OCC_MONTH": "January",
        "LAT_WGS84": 43.6,
        "LONG_WGS84": -79.5,
    }

    errors = validate_row(_bundle(), row)

    assert errors == {"OCC_DOW": "must be one of Monday, Tuesday"}


def test_validation_rejects_a_point_outside_the_training_box() -> None:
    """ADR 0003: a coordinate the model never saw a neighbour of is refused, not extrapolated."""
    row = {
        "OCC_HOUR": 0,
        "OCC_DOW": "Monday",
        "OCC_MONTH": "January",
        "LAT_WGS84": 50.0,
        "LONG_WGS84": -79.5,
    }

    errors = validate_row(_bundle(), row)

    assert errors == {"LAT_WGS84": "must be within 43.500000 and 43.700000"}


def test_validation_rejects_a_boolean_coordinate() -> None:
    """JSON ``true`` is an int to Python, and an hour of 1 is not what the caller sent."""
    row = {
        "OCC_HOUR": 0,
        "OCC_DOW": "Monday",
        "OCC_MONTH": "January",
        "LAT_WGS84": True,
        "LONG_WGS84": -79.5,
    }

    assert validate_row(_bundle(), row) == {"LAT_WGS84": "must be a number"}


def test_decision_names_the_positive_class_at_the_served_threshold() -> None:
    """The manifest's cutoff decides the name, and the label's vocabulary names it."""
    model = ServedModel(_manifest().models[0], _bundle())

    assert model.threshold == 0.2
    assert model.decision(0.2) == "VRU"
    assert model.decision(0.1999) == "not VRU"


def test_decision_follows_the_cutoff_the_manifest_names() -> None:
    """Two candidates with different cutoffs disagree on the same probability (ADR 0010)."""
    manifest = _manifest(
        (
            candidate_id("VRU", "logistic_regression", "smote", encoding="cyclic"),
            candidate_id("VRU", "logistic_regression", "adasyn", encoding="cyclic"),
        ),
    )
    strict, lenient = (
        ServedModel(model.model_copy(update={"threshold": threshold}), _bundle())
        for model, threshold in zip(manifest.models, (0.6, 0.2), strict=True)
    )

    assert strict.decision(0.4) == "not VRU"
    assert lenient.decision(0.4) == "VRU"


def test_decision_names_the_cyclist_label_as_bicycle() -> None:
    """The manifest label and the decision the client shows agree on ``BICYCLE``."""
    model = ServedModel(_manifest(label="BICYCLE").models[0], _bundle())

    assert model.decision(0.9) == "BICYCLE"
    assert model.decision(0.1) == "not BICYCLE"


def test_registry_refuses_a_label_without_a_decision_name(tmp_path: Path) -> None:
    """A new label must be given a decision name rather than leaking its column name."""
    manifest = _manifest(label="PEDESTRIAN")
    _publish(tmp_path, manifest=manifest, bundles={manifest.models[0].id: _bundle()})

    with pytest.raises(RegistryError, match="PEDESTRIAN"):
        load_registry(tmp_path)


def test_registry_is_absent_before_the_manifest_exists(tmp_path: Path) -> None:
    """An unevaluated checkout is a state the API can report, not a crash."""
    assert load_registry(tmp_path) is None


def test_registry_refuses_a_candidate_without_a_pickle(tmp_path: Path) -> None:
    """A manifest that names a missing bundle cannot be served as if it were whole."""
    missing = "vru-logistic_regression-adasyn"
    _publish(tmp_path, ids=(CANDIDATE, missing), bundles={CANDIDATE: _bundle()})

    with pytest.raises(RegistryError, match=missing):
        load_registry(tmp_path)


def test_registry_refuses_a_pickle_no_candidate_names(tmp_path: Path) -> None:
    """A stray pickle means the directory and the manifest came from different runs."""
    stray = "vru-logistic_regression-adasyn"
    _publish(tmp_path, bundles={CANDIDATE: _bundle(), stray: _bundle()})

    with pytest.raises(RegistryError, match=stray):
        load_registry(tmp_path)


def test_registry_refuses_bundles_from_different_fits(tmp_path: Path) -> None:
    """Two candidates fitted on different matrices cannot answer for one another."""
    other = "vru-logistic_regression-adasyn"
    _publish(
        tmp_path,
        ids=(CANDIDATE, other),
        bundles={
            CANDIDATE: _bundle(),
            other: _bundle(
                bounds={"LAT_WGS84": (43.0, 44.0), "LONG_WGS84": (-80.0, -79.0)},
            ),
        },
    )

    with pytest.raises(RegistryError, match="bounds"):
        load_registry(tmp_path)


def test_registry_refuses_a_manifest_without_candidates(tmp_path: Path) -> None:
    """A registry with nothing to serve is a broken artifact, not an empty one."""
    empty = Manifest(
        test=LockedTest(
            rows=20,
            sha256="a" * 64,
            labels={"VRU": LabelSummary(positives=10, rate=0.5)},
        ),
        models=(),
    )
    _publish(tmp_path, ids=(), manifest=empty, bundles={})

    with pytest.raises(RegistryError, match="no candidates"):
        load_registry(tmp_path)


def test_registry_carries_the_rows_the_split_holds_out(tmp_path: Path) -> None:
    """The sample is loaded with the registry, so a route needs no second read."""
    _publish(tmp_path)

    registry = load_registry(tmp_path)

    assert registry is not None
    assert registry.test_rows.sampled == 1
    assert registry.test_rows.rows[0].VRU is True


def test_registry_refuses_a_directory_without_the_rows(tmp_path: Path) -> None:
    """A registry that cannot show the rows it was measured on is incomplete."""
    _publish(tmp_path)
    (tmp_path / TEST_ROWS_FILE).unlink()

    with pytest.raises(RegistryError, match=r"test\-rows\.json is missing"):
        load_registry(tmp_path)


def test_registry_refuses_rows_from_another_split(tmp_path: Path) -> None:
    """Rows from a different partition would be read against scores they do not belong to."""
    manifest = _manifest()
    _publish(tmp_path, manifest=manifest, rows=_rows(manifest, sha256="b" * 64))

    with pytest.raises(RegistryError, match="different split"):
        load_registry(tmp_path)


@pytest.mark.skipif(
    not (MODELS_DIR / MANIFEST_FILE).is_file(),
    reason="the committed artifacts are not in this checkout",
)
def test_committed_artifacts_load_and_score() -> None:
    """The shipped pickles unpickle in this environment and answer with a probability."""
    registry = load_registry(MODELS_DIR)

    assert registry is not None
    assert len(registry.models) == 17
    assert registry.test_rows.test == registry.manifest.test
    assert 0 < registry.test_rows.sampled <= registry.test_rows.test.rows
    model = registry.models[0]
    latitude, longitude = registry.nodes[0]
    row = {
        "OCC_HOUR": 8,
        "OCC_DOW": "Monday",
        "OCC_MONTH": "January",
        "LAT_WGS84": latitude,
        "LONG_WGS84": longitude,
    }
    assert 0.0 <= model.probability(row) <= 1.0
