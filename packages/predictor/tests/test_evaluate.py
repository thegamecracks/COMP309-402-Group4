"""The evaluate stage's guards and the artifacts one run publishes."""

import json
import pickle
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
from comp309.predictor.artifacts import (
    COMPARISON_FILE,
    EVALUATION_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    SPLIT_STATS_FILE,
    TEST_FILE,
    TEST_ROWS_FILE,
    TRAIN_FILE,
)
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.evaluation import Evaluation, Manifest
from comp309.predictor.figures import apply_style
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import SplitStats
from comp309.predictor.metrics import (
    Algorithm,
    CandidateRecord,
    CvScores,
    Encoding,
    Execution,
    Metrics,
    MetricsError,
    Tier,
    Validation,
)
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages import evaluate
from comp309.predictor.transformers import MONTHS, WEEKDAYS, CollisionCleaner, CyclicTimeEncoder
from conftest import Repo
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
    "vru-decision_tree-smote",
    "vru-decision_tree-adasyn",
)
BASELINE_ID = "vru-logistic_regression-none-cyclic"
ONEHOT_ID = "vru-logistic_regression-none-onehot"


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
    tier: Tier,
    encoding: Encoding,
) -> CandidateRecord:
    return CandidateRecord(
        id=candidate_id,
        artifact=f"{candidate_id}.pkl",
        label=LABEL,
        algorithm=algorithm,
        tier=tier,
        class_weight="balanced" if tier == "weighted" else None,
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
        threshold=0.2,
        threshold_objective="f1",
        threshold_folds=3,
    )


def _run(repo: Repo) -> None:
    """Run stage 6 against one synthetic repository."""
    evaluate.run(
        processed_dir=repo.processed,
        models_dir=repo.models,
        figures_dir=repo.figures,
    )


def _small_repo(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
    *,
    test_digest: str | None = None,
    drop: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
    bundle_features: tuple[str, ...] = FEATURE_COLUMNS,
    train_sha256: str = TRAIN_SHA256,
) -> None:
    """Write a synthetic locked split and fitted matrix into ``repo``."""
    processed = repo.processed
    processed.mkdir()
    models = repo.models
    models.mkdir()
    monkeypatch.setattr(evaluate, "BOOTSTRAP_DRAWS", 5)
    monkeypatch.setattr(evaluate, "N_JOBS", 1)
    monkeypatch.setattr(evaluate, "pinned", nullcontext)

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
    baseline = _bundle(_pipeline(_frame(TRAIN_ROWS, seed=12), onehot=False))
    # The two resampled candidates share one fitted pipeline, so their predictions are
    # bit-identical: that is the degenerate pair the report has to flag.
    bundles = dict.fromkeys(MATRIX_IDS, cyclic) | {
        BASELINE_ID: baseline,
        ONEHOT_ID: onehot,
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
                tier="smote",
                encoding="cyclic",
            ),
            _record(
                MATRIX_IDS[1],
                algorithm="decision_tree",
                tier="adasyn",
                encoding="cyclic",
            ),
            _record(
                BASELINE_ID,
                algorithm="logistic_regression",
                tier="none",
                encoding="cyclic",
            ),
            _record(
                ONEHOT_ID,
                algorithm="logistic_regression",
                tier="none",
                encoding="onehot",
            ),
        ),
    )
    (models / METRICS_FILE).write_text(metrics.model_dump_json(indent=2) + "\n")


@dataclass(frozen=True)
class Published:
    """One module-wide ``evaluate.run()``, the tree it wrote, and its style calls."""

    repo: Repo
    style_calls: tuple[None, ...]


@pytest.fixture(scope="module")
def published(tmp_path_factory: pytest.TempPathFactory) -> Published:
    """Publish one evaluation for the tests that assert a different part of it."""
    repo = Repo(tmp_path_factory.mktemp("evaluate"))
    style_calls: list[None] = []
    real_style = apply_style

    def _spy() -> None:
        """Record the call and then apply the style, so the figures still match."""
        style_calls.append(None)
        real_style()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evaluate, "apply_style", _spy)
        _small_repo(repo, patch)
        _run(repo)
    return Published(repo, tuple(style_calls))


def test_evaluate_publishes_the_report_registry_and_figures(published: Published) -> None:
    """One run writes the three artifacts the API and the report read, plus the figures."""
    models = published.repo.models

    manifest = json.loads((models / MANIFEST_FILE).read_text())
    evaluation = json.loads((models / EVALUATION_FILE).read_text())
    report = (models / COMPARISON_FILE).read_text()

    assert manifest["test"]["rows"] == TEST_ROWS
    assert "default" not in manifest
    ids = [model["id"] for model in manifest["models"]]
    assert sorted(ids) == sorted((*MATRIX_IDS, BASELINE_ID, ONEHOT_ID))
    average_precisions = [model["metrics"]["average_precision"] for model in manifest["models"]]
    assert average_precisions == sorted(average_precisions, reverse=True)
    assert all("tier" in model for model in manifest["models"])
    assert all(
        "class_weight" not in model and "control" not in model for model in manifest["models"]
    )
    assert all("average_precision_ci" in model["metrics"] for model in manifest["models"])

    assert len(evaluation["candidates"]) == 4
    assert (
        evaluation["test"]["sha256"]
        == sha256(
            (published.repo.processed / TEST_FILE).read_bytes(),
        ).hexdigest()
    )
    duplicates = {
        candidate["id"]: candidate["duplicate_of"]
        for candidate in evaluation["candidates"]
        if candidate["duplicate_of"]
    }
    assert duplicates == {MATRIX_IDS[1]: MATRIX_IDS[0]}

    assert "## Recommendation" in report
    assert f"`{ONEHOT_ID}`" in report
    figures = published.repo.figures / "evaluate"
    assert (figures / "roc-vru.png").is_file()
    assert (figures / "roc-encoding-ablation.png").is_file()
    for candidate_id in (*MATRIX_IDS, BASELINE_ID, ONEHOT_ID):
        assert (figures / candidate_id / "confusion.png").is_file()
        assert (figures / candidate_id / "roc.png").is_file()


def test_evaluate_publishes_the_rows_the_api_serves(published: Published) -> None:
    """The sample describes the split the manifest scores, so a reader cannot see two.

    The partition here is smaller than the artifact's sample size, so every row is drawn
    and the file's own count is the partition's: a sample that silently stopped short of
    the rows it claims would still pass a check against ``SAMPLE_SIZE``.
    """
    models = published.repo.models
    manifest = json.loads((models / MANIFEST_FILE).read_text())
    rows = json.loads((models / TEST_ROWS_FILE).read_text())

    assert rows["test"] == manifest["test"]
    assert rows["seed"] == 42
    assert rows["sampled"] == len(rows["rows"]) == TEST_ROWS
    assert sum(1 for row in rows["rows"] if row["VRU"]) == 6
    assert [row["index"] for row in rows["rows"]] == list(range(TEST_ROWS))


def test_evaluate_publishes_both_operating_points(published: Published) -> None:
    """The manifest names each candidate's cutoff, and both matrices are measured."""
    models = published.repo.models
    manifest = Manifest.model_validate_json((models / MANIFEST_FILE).read_text())
    evaluation = Evaluation.model_validate_json((models / EVALUATION_FILE).read_text())
    metrics = Metrics.model_validate_json((models / METRICS_FILE).read_text())
    cutoffs = {record.id: record.threshold for record in metrics.candidates}

    assert {model.id: model.threshold for model in manifest.models} == cutoffs
    for candidate in evaluation.candidates:
        confusion = candidate.confusion_at_threshold
        positives = evaluation.test.labels[candidate.label].positives
        assert candidate.threshold == cutoffs[candidate.id]
        assert confusion.total == candidate.confusion.total == evaluation.test.rows
        assert candidate.tuned.recall == pytest.approx(confusion.true_positive / positives)
        predicted = confusion.true_positive + confusion.false_positive
        assert candidate.tuned.precision == pytest.approx(
            confusion.true_positive / predicted if predicted else 0.0,
        )


def test_evaluate_refuses_a_test_file_that_does_not_match_the_lock(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hand-edited test partition would publish a score no split produced."""
    _small_repo(repo, monkeypatch, test_digest="c" * 64)

    with pytest.raises(RuntimeError, match="does not match the digest locked"):
        _run(repo)


def test_evaluate_refuses_a_missing_bundle(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A metrics entry with no pickle would be reported with another model's scores."""
    _small_repo(repo, monkeypatch, drop=(MATRIX_IDS[1],))

    with pytest.raises(RuntimeError, match=MATRIX_IDS[1]):
        _run(repo)


def test_evaluate_refuses_a_bundle_the_metrics_do_not_name(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale pickle means the directory and the published comparison disagree."""
    _small_repo(repo, monkeypatch, extra=("vru-logistic_regression-adasyn-unweighted",))

    with pytest.raises(RuntimeError, match="nothing names"):
        _run(repo)


def test_evaluate_refuses_a_bundle_fitted_on_other_features(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bundle from an older feature set would score rows in the wrong order."""
    reordered = (FEATURE_COLUMNS[1], FEATURE_COLUMNS[0], *FEATURE_COLUMNS[2:])
    _small_repo(repo, monkeypatch, bundle_features=reordered)

    with pytest.raises(RuntimeError, match="was fitted on"):
        _run(repo)


def test_evaluate_refuses_metrics_measured_on_another_training_split(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scores from a matrix fitted on different rows cannot be compared to this test set."""
    _small_repo(repo, monkeypatch, train_sha256="d" * 64)

    with pytest.raises(MetricsError, match="different"):
        _run(repo)


def test_evaluate_refuses_a_missing_metrics_document(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without stage 5's record there is no candidate list to score."""
    _small_repo(repo, monkeypatch)
    (repo.models / METRICS_FILE).unlink()

    with pytest.raises(MetricsError, match="is missing"):
        _run(repo)


def test_evaluate_refuses_metrics_that_are_not_a_document(
    repo: Repo,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record from another schema names no candidates this stage can score."""
    _small_repo(repo, monkeypatch)
    (repo.models / METRICS_FILE).write_text('{"candidates": []}\n', encoding="utf-8")

    with pytest.raises(MetricsError, match="not a metrics document"):
        _run(repo)


def test_evaluate_applies_the_shared_figure_style(published: Published) -> None:
    """Stage 6 and stage 1 must draw the same chart, so stage 6 applies the shared style."""
    assert published.style_calls == (None,)
