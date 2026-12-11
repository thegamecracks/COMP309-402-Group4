"""The evaluate stage's guards and the artifacts one run publishes."""

import json
import pickle
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import SPLIT_STATS_FILE, TEST_FILE, TRAIN_FILE, SplitStats
from comp309.predictor.metrics import (
    METRICS_FILE,
    Algorithm,
    Balance,
    CandidateRecord,
    CvScores,
    Encoding,
    Execution,
    Metrics,
    MetricsError,
    Validation,
)
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import evaluate
from comp309.predictor.stages.features import FEATURE_COLUMNS
from comp309.predictor.transformers import MONTHS, WEEKDAYS, CollisionCleaner, CyclicTimeEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

TEST_ROWS = 60
TRAIN_ROWS = 540
ROWS = TRAIN_ROWS + TEST_ROWS
TRAIN_SHA256 = "b" * 64
COORDINATES = ("LAT_WGS84", "LONG_WGS84")
TIME_COLUMNS = ("OCC_HOUR", "OCC_DOW", "OCC_MONTH")

MATRIX_IDS = (
    "vru-decision_tree-smote-unweighted",
    "vru-decision_tree-smote-balanced",
)
CONTROL_ID = "vru-logistic_regression-control-onehot"
CONTROL_CYCLIC_ID = "vru-logistic_regression-control-cyclic"


def _frame(rows: int, *, seed: int) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    numbers = np.arange(rows)
    return pd.DataFrame(
        {
            "OCC_HOUR": generator.integers(0, 24, size=rows),
            "OCC_DOW": generator.choice(list(WEEKDAYS), size=rows),
            "OCC_MONTH": generator.choice(list(MONTHS), size=rows),
            "LAT_WGS84": 43.6 + generator.integers(0, 10, size=rows) / 100,
            "LONG_WGS84": -79.5 + generator.integers(0, 10, size=rows) / 100,
            LABEL: (numbers % 10 == 0).astype(int),
            SECONDARY_LABEL: (numbers % 30 == 0).astype(int),
        },
    )


def _pipeline(frame: pd.DataFrame, *, onehot: bool) -> Pipeline:
    """Fit the documented pipeline shape, in either encoding, on a small frame."""
    if onehot:
        time: ColumnTransformer = ColumnTransformer(
            [
                ("onehot", OneHotEncoder(handle_unknown="ignore"), list(TIME_COLUMNS)),
                ("coordinates", "passthrough", list(COORDINATES)),
            ],
        )
    else:
        time = ColumnTransformer(
            [
                (
                    "cyclic",
                    Pipeline(
                        [
                            (
                                "ordinal",
                                OrdinalEncoder(
                                    categories=[
                                        list(range(24)),
                                        list(WEEKDAYS),
                                        list(MONTHS),
                                    ],
                                ),
                            ),
                            ("cyclic", CyclicTimeEncoder()),
                        ],
                    ),
                    list(TIME_COLUMNS),
                ),
                ("coordinates", "passthrough", list(COORDINATES)),
            ],
        )
    pipeline = Pipeline(
        [
            ("clean", CollisionCleaner()),
            ("encode", time),
            ("model", LogisticRegression(max_iter=500)),
        ],
    )
    pipeline.fit(frame[list(FEATURE_COLUMNS)], frame[LABEL])
    return pipeline


def _bundle(pipeline: Pipeline, *, features: tuple[str, ...] = FEATURE_COLUMNS) -> ModelBundle:
    return ModelBundle(
        pipeline=pipeline,
        features=features,
        categories={
            "OCC_HOUR": tuple(range(24)),
            "OCC_DOW": tuple(WEEKDAYS),
            "OCC_MONTH": tuple(MONTHS),
        },
        bounds={"LAT_WGS84": (43.6, 43.7), "LONG_WGS84": (-79.5, -79.4)},
        nodes=((43.65, -79.45),),
    )


def _record(
    candidate_id: str,
    *,
    algorithm: Algorithm,
    balance: Balance,
    encoding: Encoding,
    weighted: bool,
) -> CandidateRecord:
    return CandidateRecord(
        id=candidate_id,
        artifact=f"{candidate_id}.pkl",
        label=LABEL,
        algorithm=algorithm,
        balance=balance,
        class_weight="balanced" if weighted else None,
        encoding=encoding,
        random_state=42,
        search_space={},
        search_iterations=1,
        parameters={},
        sampling=None,
        cv_scores=CvScores(
            average_precision=0.05,
            roc_auc=0.5,
            precision=0.0,
            recall=0.0,
            f1=0.0,
        ),
    )


def _small_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    test_digest: str | None = None,
    drop: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
    bundle_features: tuple[str, ...] = FEATURE_COLUMNS,
    train_sha256: str = TRAIN_SHA256,
) -> Path:
    """Write a synthetic locked split and fitted matrix; return the models directory."""
    processed = tmp_path / "processed"
    processed.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(evaluate, "PROCESSED_DIR", processed)
    monkeypatch.setattr(evaluate, "MODELS_DIR", models)
    monkeypatch.setattr(evaluate, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(evaluate, "BOOTSTRAP_DRAWS", 5)
    monkeypatch.setattr(evaluate, "N_JOBS", 1)
    monkeypatch.setattr(evaluate, "_limit_workers", lambda: None)

    frame = _frame(TEST_ROWS, seed=3)
    test = processed / TEST_FILE
    frame.to_csv(test, index=False)
    stats = SplitStats(
        method="StratifiedShuffleSplit",
        n_splits=1,
        random_state=42,
        stratify_columns=(LABEL,),
        train_fraction=TRAIN_ROWS / ROWS,
        test_fraction=TEST_ROWS / ROWS,
        rows=ROWS,
        train_rows=TRAIN_ROWS,
        test_rows=TEST_ROWS,
        train_labels={"vru_positive": 54, "vru_rate": 54 / TRAIN_ROWS},
        test_labels={"vru_positive": 6, "vru_rate": 6 / TEST_ROWS},
        sha256={
            TRAIN_FILE: TRAIN_SHA256,
            TEST_FILE: test_digest or sha256(test.read_bytes()).hexdigest(),
        },
    )
    (processed / SPLIT_STATS_FILE).write_text(stats.model_dump_json(indent=2) + "\n")

    trained = _frame(TRAIN_ROWS, seed=11)
    cyclic = _bundle(_pipeline(trained, onehot=False), features=bundle_features)
    onehot = _bundle(_pipeline(trained, onehot=True))
    cyclic_control = _bundle(_pipeline(_frame(TRAIN_ROWS, seed=12), onehot=False))
    # The two matrix candidates share one fitted pipeline, so their predictions are
    # bit-identical: that is the degenerate pair the report has to flag.
    bundles = dict.fromkeys(MATRIX_IDS, cyclic) | {
        CONTROL_ID: onehot,
        CONTROL_CYCLIC_ID: cyclic_control,
    }
    for candidate_id, bundle in bundles.items():
        if candidate_id in drop:
            continue
        with (models / f"{candidate_id}.pkl").open("wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    for candidate_id in extra:
        with (models / f"{candidate_id}.pkl").open("wb") as handle:
            pickle.dump(cyclic, handle, protocol=pickle.HIGHEST_PROTOCOL)

    metrics = Metrics(
        train_rows=TRAIN_ROWS,
        train_sha256=train_sha256,
        random_state=42,
        versions={"scikit_learn": "1.9.1", "imbalanced_learn": "0.14.2"},
        execution=Execution(n_jobs=1, blas_threads=1),
        minimum_node_collisions=3,
        validation=Validation(folds=3, refit_metric="average_precision"),
        candidates=(
            _record(
                MATRIX_IDS[0],
                algorithm="decision_tree",
                balance="smote",
                encoding="cyclic",
                weighted=False,
            ),
            _record(
                MATRIX_IDS[1],
                algorithm="decision_tree",
                balance="smote",
                encoding="cyclic",
                weighted=True,
            ),
            _record(
                CONTROL_ID,
                algorithm="logistic_regression",
                balance="passthrough",
                encoding="onehot",
                weighted=False,
            ),
            _record(
                CONTROL_CYCLIC_ID,
                algorithm="logistic_regression",
                balance="passthrough",
                encoding="cyclic",
                weighted=False,
            ),
        ),
    )
    (models / METRICS_FILE).write_text(metrics.model_dump_json(indent=2) + "\n")
    return models


@dataclass(frozen=True)
class Published:
    """One module-wide ``evaluate.run()``, the tree it wrote, and its style calls."""

    root: Path
    models: Path
    style_calls: tuple[None, ...]


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> Published:
    """Publish one evaluation for the tests that assert a different part of it."""
    root = tmp_path_factory.mktemp("evaluate")
    style_calls: list[None] = []
    real_style = evaluate.apply_style

    def _spy() -> None:
        """Record the call and then apply the style, so the figures still match."""
        style_calls.append(None)
        real_style()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate, "apply_style", _spy)
        models = _small_repo(root, patch)
        evaluate.run()
    return Published(root, models, tuple(style_calls))


def test_evaluate_publishes_the_report_registry_and_figures(published: Published) -> None:
    """One run writes the three artifacts the API and the report read, plus the figures."""
    models = published.models

    manifest = json.loads((models / evaluate.MANIFEST_FILE).read_text())
    evaluation = json.loads((models / evaluate.EVALUATION_FILE).read_text())
    report = (models / evaluate.COMPARISON_FILE).read_text()

    assert manifest["test"]["rows"] == TEST_ROWS
    assert "default" not in manifest
    ids = [model["id"] for model in manifest["models"]]
    assert sorted(ids) == sorted((*MATRIX_IDS, CONTROL_ID, CONTROL_CYCLIC_ID))
    average_precisions = [model["metrics"]["average_precision"] for model in manifest["models"]]
    assert average_precisions == sorted(average_precisions, reverse=True)
    assert [model["control"] for model in manifest["models"]].count(True) == 2
    assert all("average_precision_ci" in model["metrics"] for model in manifest["models"])

    assert len(evaluation["candidates"]) == 4
    assert (
        evaluation["test"]["sha256"]
        == sha256(
            (published.root / "processed" / TEST_FILE).read_bytes(),
        ).hexdigest()
    )
    duplicates = {
        candidate["id"]: candidate["duplicate_of"]
        for candidate in evaluation["candidates"]
        if candidate["duplicate_of"]
    }
    assert duplicates == {MATRIX_IDS[1]: MATRIX_IDS[0]}

    assert "## Recommendation" in report
    assert f"`{CONTROL_ID}`" in report
    figures = published.root / "figures" / "evaluate"
    assert (figures / "roc-vru.png").is_file()
    assert (figures / "roc-control-ablation.png").is_file()
    for candidate_id in (*MATRIX_IDS, CONTROL_ID, CONTROL_CYCLIC_ID):
        assert (figures / candidate_id / "confusion.png").is_file()
        assert (figures / candidate_id / "roc.png").is_file()


def test_evaluate_refuses_a_test_file_that_does_not_match_the_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hand-edited test partition would publish a score no split produced."""
    _small_repo(tmp_path, monkeypatch, test_digest="c" * 64)

    with pytest.raises(RuntimeError, match="does not match the digest locked"):
        evaluate.run()


def test_evaluate_refuses_a_missing_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A metrics entry with no pickle would be reported with another model's scores."""
    _small_repo(tmp_path, monkeypatch, drop=(MATRIX_IDS[1],))

    with pytest.raises(RuntimeError, match=MATRIX_IDS[1]):
        evaluate.run()


def test_evaluate_refuses_a_bundle_the_metrics_do_not_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale pickle means the directory and the published comparison disagree."""
    _small_repo(tmp_path, monkeypatch, extra=("vru-logistic_regression-adasyn-unweighted",))

    with pytest.raises(RuntimeError, match="nothing names"):
        evaluate.run()


def test_evaluate_refuses_a_bundle_fitted_on_other_features(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bundle from an older feature set would score rows in the wrong order."""
    reordered = (FEATURE_COLUMNS[1], FEATURE_COLUMNS[0], *FEATURE_COLUMNS[2:])
    _small_repo(tmp_path, monkeypatch, bundle_features=reordered)

    with pytest.raises(RuntimeError, match="was fitted on"):
        evaluate.run()


def test_evaluate_refuses_metrics_measured_on_another_training_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scores from a matrix fitted on different rows cannot be compared to this test set."""
    _small_repo(tmp_path, monkeypatch, train_sha256="d" * 64)

    with pytest.raises(MetricsError, match="different"):
        evaluate.run()


def test_evaluate_refuses_a_missing_metrics_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without stage 5's record there is no candidate list to score."""
    models = _small_repo(tmp_path, monkeypatch)
    (models / METRICS_FILE).unlink()

    with pytest.raises(MetricsError, match="is missing"):
        evaluate.run()


def test_evaluate_refuses_metrics_that_are_not_a_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record from another schema names no candidates this stage can score."""
    models = _small_repo(tmp_path, monkeypatch)
    (models / METRICS_FILE).write_text('{"candidates": []}\n', encoding="utf-8")

    with pytest.raises(MetricsError, match="not a metrics document"):
        evaluate.run()


def test_evaluate_applies_the_shared_figure_style(published: Published) -> None:
    """Stage 6 and stage 1 must draw the same chart, so stage 6 applies the shared style."""
    assert published.style_calls == (None,)
