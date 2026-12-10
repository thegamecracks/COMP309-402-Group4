"""The evaluation artifacts' schema, which both the stage and the API write through."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from comp309.predictor.evaluation import (
    Balance,
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Encoding,
    Evaluation,
    FloatArray,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
    RocCurve,
    bootstrap_scores,
    confusion_at,
    degeneracy,
    draw_indices,
    importances,
    interval,
    positive_probabilities,
    ranking_scores,
    render_comparison,
    render_confusion,
    render_roc,
    roc_curve,
    threshold_scores,
)
from comp309.predictor.stages.features import FEATURE_COLUMNS
from comp309.predictor.transformers import MONTHS, WEEKDAYS, CollisionCleaner, CyclicTimeEncoder
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROWS = 100
SHA256 = "a" * 64


def _test_summary(positives: int = 10) -> LockedTest:
    return LockedTest(
        rows=ROWS,
        sha256=SHA256,
        labels={"VRU": LabelSummary(positives=positives, rate=positives / ROWS)},
    )


def _metrics(average_precision: float = 0.5) -> ModelMetrics:
    return ModelMetrics(
        precision=0.1,
        recall=0.5,
        f1=0.16,
        average_precision=average_precision,
        average_precision_ci=Interval(low=0.4, high=0.6),
        roc_auc=0.6,
    )


def _model(
    candidate_id: str,
    label: str = "VRU",
    average_precision: float = 0.5,
    *,
    balance: Balance = "smote",
    control: bool = False,
) -> ManifestModel:
    encoding: Encoding = "onehot" if control else "cyclic"
    return ManifestModel(
        id=candidate_id,
        label=label,
        algorithm="logistic_regression",
        balance=balance,
        class_weight=None if control else "balanced",
        encoding=encoding,
        control=control,
        metrics=_metrics(average_precision),
    )


def _candidate(
    candidate_id: str,
    label: str = "VRU",
    *,
    true_positive: int = 10,
    true_negative: int | None = None,
    near_duplicate_of: tuple[str, ...] = (),
) -> CandidateEvaluation:
    return CandidateEvaluation(
        id=candidate_id,
        label=label,
        control=False,
        metrics=_metrics(),
        confusion=Confusion(
            true_positive=true_positive,
            false_positive=10,
            true_negative=(ROWS - true_positive - 10 if true_negative is None else true_negative),
            false_negative=0,
        ),
        cv_average_precision=0.5,
        duplicate_of=None,
        near_duplicate_of=near_duplicate_of,
        max_probability_delta=0.0,
        importance={
            "OCC_HOUR": 0.2,
            "OCC_DOW": 0.2,
            "OCC_MONTH": 0.2,
            "LAT_WGS84": 0.2,
            "LONG_WGS84": 0.2,
        },
        importance_by_column={"OCC_HOUR_sin": 0.1, "OCC_HOUR_cos": 0.1},
    )


def test_interval_rejects_inversion() -> None:
    """An interval that reads backwards would render as a negative width."""
    with pytest.raises(ValidationError, match="inverted"):
        Interval(low=0.6, high=0.4)


def test_test_summary_rejects_a_rate_that_contradicts_its_counts() -> None:
    """The caption the client shows is derived from these two fields, so they must agree."""
    with pytest.raises(ValidationError, match="reports rate"):
        LockedTest(
            rows=ROWS,
            sha256=SHA256,
            labels={"VRU": LabelSummary(positives=10, rate=0.5)},
        )


def test_manifest_rejects_a_repeated_id() -> None:
    """Two entries for one id would make the registry ambiguous to select from."""
    with pytest.raises(ValidationError, match="repeats a candidate id"):
        Manifest(test=_test_summary(), models=(_model("vru-a"), _model("vru-a")))


def test_manifest_rejects_a_group_split_by_another_label() -> None:
    """Interleaving labels compares average precisions across different base rates."""
    models = (
        _model("vru-a"),
        _model("bicycle-a", "BICYCLE_LABEL"),
        _model("vru-b", average_precision=0.4),
    )
    with pytest.raises(ValidationError, match="outside its VRU group"):
        Manifest(test=_test_summary(), models=models)


def test_manifest_rejects_an_ascending_group() -> None:
    """The order is what lets the client open on the best candidate without sorting."""
    models = (_model("vru-a", average_precision=0.4), _model("vru-b", average_precision=0.6))
    with pytest.raises(ValidationError, match="must rank descending"):
        Manifest(test=_test_summary(), models=models)


def test_manifest_groups_candidates_in_ranked_order() -> None:
    """A well-formed registry keeps each label's candidates together and descending."""
    models = (
        _model("vru-a", average_precision=0.6),
        _model("vru-b", average_precision=0.4),
        _model("bicycle-a", "BICYCLE_LABEL", average_precision=0.5),
    )
    manifest = Manifest(test=_test_summary(), models=models)

    assert [model.id for model in manifest.group("VRU")] == ["vru-a", "vru-b"]
    assert [model.id for model in manifest.group("BICYCLE_LABEL")] == ["bicycle-a"]


def test_manifest_rejects_a_control_that_resamples() -> None:
    """The controls are the encoding ablation, so their balance is the ablation's control."""
    with pytest.raises(ValidationError, match="balances with"):
        _model("vru-control", balance="smote", control=True)


def test_manifest_rejects_a_sampled_candidate_marked_as_passthrough() -> None:
    """The inverse mistake would serve a matrix row the report treats as an ablation."""
    with pytest.raises(ValidationError, match="is not a control"):
        _model("vru-matrix", balance="passthrough", control=False)


def test_evaluation_rejects_a_confusion_matrix_that_misses_rows() -> None:
    """Every scored row has one cell, so a matrix that loses rows is not a measurement."""
    with pytest.raises(ValidationError, match="accounts for"):
        Evaluation(
            test=_test_summary(),
            random_state=42,
            bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
            versions={"scikit_learn": "1.9.1"},
            candidates=(_candidate("vru-a", true_negative=50),),
        )


def test_evaluation_rejects_a_degeneracy_flag_for_an_unknown_candidate() -> None:
    """A flag naming an absent candidate is a stale artifact, not a finding."""
    with pytest.raises(ValidationError, match="unknown candidate"):
        Evaluation(
            test=_test_summary(),
            random_state=42,
            bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
            versions={"scikit_learn": "1.9.1"},
            candidates=(_candidate("vru-a", near_duplicate_of=("vru-gone",)),),
        )


def test_evaluation_round_trips_through_json() -> None:
    """The stage writes JSON and the API reads it back, so the encoding must be lossless."""
    evaluation = Evaluation(
        test=_test_summary(),
        random_state=42,
        bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
        versions={"scikit_learn": "1.9.1"},
        candidates=(_candidate("vru-a"), _candidate("vru-b")),
    )

    assert Evaluation.model_validate_json(evaluation.model_dump_json()) == evaluation


def _target(rows: int, rate: float, *, seed: int = 0) -> npt.NDArray[np.bool_]:
    generator = np.random.default_rng(seed)
    return generator.random(rows) < rate


def _probabilities(target: npt.NDArray[np.bool_], *, separation: float = 1.0) -> FloatArray:
    """Rank the positives above the negatives, with noise so the ranking is imperfect."""
    generator = np.random.default_rng(7)
    noise = generator.normal(scale=1.0, size=target.size)
    return 1 / (1 + np.exp(-(separation * target.astype(float) + noise)))


def _fitted_pipeline(
    features: pd.DataFrame,
    target: npt.NDArray[np.bool_],
) -> Pipeline:
    """Build the documented pipeline shape and fit it on a small synthetic frame."""
    time = Pipeline(
        [
            (
                "ordinal",
                OrdinalEncoder(categories=[list(range(24)), list(WEEKDAYS), list(MONTHS)]),
            ),
            ("cyclic", CyclicTimeEncoder()),
        ],
    )
    encode = ColumnTransformer(
        [
            ("time", time, ["OCC_HOUR", "OCC_DOW", "OCC_MONTH"]),
            ("coordinates", "passthrough", ["LAT_WGS84", "LONG_WGS84"]),
        ],
    )
    pipeline = Pipeline(
        [
            ("clean", CollisionCleaner()),
            ("encode", encode),
            ("model", LogisticRegression(max_iter=500)),
        ],
    )
    pipeline.fit(features, target)
    return pipeline


def _features(rows: int, *, seed: int = 0) -> pd.DataFrame:
    generator = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "OCC_HOUR": generator.integers(0, 24, rows),
            "OCC_DOW": generator.choice(list(WEEKDAYS), rows),
            "OCC_MONTH": generator.choice(list(MONTHS), rows),
            "LAT_WGS84": generator.normal(43.7, 0.1, rows),
            "LONG_WGS84": generator.normal(-79.4, 0.1, rows),
        },
    )


def test_confusion_counts_every_row_at_the_served_threshold() -> None:
    """A matrix that loses rows cannot be reconciled against the test set's row count."""
    target = np.array([True, True, False, False, False])
    probabilities = np.array([0.9, 0.2, 0.8, 0.1, 0.5])

    confusion = confusion_at(target, probabilities)

    assert confusion.true_positive == 1
    assert confusion.false_negative == 1
    assert confusion.false_positive == 2
    assert confusion.true_negative == 1
    assert confusion.total == target.size


def test_threshold_scores_are_zero_when_no_probability_clears_the_threshold() -> None:
    """The control pair's zero recall at 0.5 is a threshold effect, not a scoring bug."""
    target = _target(200, 0.2)
    probabilities = np.full(target.size, 0.13)

    precision, recall, f1 = threshold_scores(target, probabilities)

    assert (precision, recall, f1) == (0.0, 0.0, 0.0)


def test_draws_are_reproducible_and_keep_the_class_balance() -> None:
    """A rerun must resample the same rows, and a stratified draw must keep the prior."""
    target = _target(500, 0.1)

    first = list(draw_indices(target, draws=3, seed=42, stratified=True))
    second = list(draw_indices(target, draws=3, seed=42, stratified=True))
    other = list(draw_indices(target, draws=3, seed=43, stratified=True))

    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    assert not np.array_equal(first[0], other[0])
    for indices in first:
        assert np.count_nonzero(target[indices]) == np.count_nonzero(target)


def test_bootstrap_scores_are_paired_across_candidates() -> None:
    """Pairing is what makes a difference between two candidates' intervals meaningful."""
    target = _target(500, 0.15)
    probabilities = _probabilities(target)

    alone = bootstrap_scores(target, probabilities, draws=50, seed=42, stratified=True)
    shared = bootstrap_scores(target, probabilities.copy(), draws=50, seed=42, stratified=True)

    assert np.array_equal(alone, shared)


def test_interval_brackets_the_point_estimate() -> None:
    """An interval that excludes the reported score would contradict the table."""
    target = _target(2000, 0.2)
    probabilities = _probabilities(target)
    point, _ = ranking_scores(target, probabilities)
    scores = bootstrap_scores(target, probabilities, draws=200, seed=42, stratified=True)

    bracket = interval(scores)

    assert bracket.low <= point <= bracket.high
    assert bracket.low < bracket.high


def test_degeneracy_separates_identical_from_indistinguishable() -> None:
    """The two tiers answer different questions, so a clone is not merely 'near'."""
    target = _target(2000, 0.2)
    base = _probabilities(target)
    noisy = np.clip(base + np.random.default_rng(1).normal(scale=1e-6, size=base.size), 0, 1)
    inverted = 1 - base
    probabilities = {"a": base, "a-clone": base.copy(), "a-noisy": noisy, "b": inverted}
    scores = {
        candidate: bootstrap_scores(target, values, draws=200, seed=42, stratified=True)
        for candidate, values in probabilities.items()
    }

    verdicts = degeneracy(probabilities, scores)

    assert verdicts["a"].duplicate_of is None
    assert verdicts["a-clone"].duplicate_of == "a"
    assert verdicts["a-noisy"].duplicate_of is None
    assert "a" in verdicts["a-noisy"].near_duplicate_of
    assert "b" not in verdicts["a-noisy"].near_duplicate_of
    assert verdicts["b"].near_duplicate_of == ()
    assert verdicts["a-clone"].max_probability_delta == 0.0


def test_importances_aggregate_to_the_five_inputs() -> None:
    """The review reads shares per input, so the encoded columns must fold back onto them."""
    features = _features(400)
    target = _target(400, 0.3)
    pipeline = _fitted_pipeline(features, target)

    by_input, by_column = importances(pipeline, list(FEATURE_COLUMNS))

    assert set(by_input) == set(FEATURE_COLUMNS)
    assert sum(by_input.values()) == pytest.approx(1.0)
    assert any(name.endswith("OCC_HOUR_sin") for name in by_column)
    assert by_input["OCC_HOUR"] == pytest.approx(
        sum(share for name, share in by_column.items() if "OCC_HOUR_" in name),
    )


def test_importances_reject_an_encoded_column_that_names_no_input() -> None:
    """A silently unmatched column would understate the input it belongs to."""
    features = _features(400)
    target = _target(400, 0.3)
    pipeline = _fitted_pipeline(features, target)

    with pytest.raises(ValueError, match="names none of the inputs"):
        importances(pipeline, ["OCC_HOUR"])


def test_positive_probabilities_use_the_positive_class_column() -> None:
    """Scoring the wrong column would report the negative class's ranking as the model's."""
    features = _features(400)
    target = _target(400, 0.3)
    pipeline = _fitted_pipeline(features, target)

    probabilities = positive_probabilities(pipeline, features)

    assert np.array_equal(probabilities, pipeline.predict_proba(features)[:, 1])


def _evaluation() -> Evaluation:
    """Build a small matrix with a control pair and one degenerate pair, for the renderer."""
    metrics = {
        "vru-decision_tree-smote-unweighted": (0.30, 0.28, 0.32),
        "vru-decision_tree-smote-balanced": (0.30, 0.28, 0.32),
        "vru-logistic_regression-smote-balanced": (0.20, 0.18, 0.22),
        "vru-logistic_regression-control-onehot": (0.22, 0.19, 0.25),
        "vru-logistic_regression-control-cyclic": (0.18, 0.15, 0.21),
    }
    candidates = []
    for candidate_id, (average_precision, low, high) in metrics.items():
        candidates.append(
            CandidateEvaluation(
                id=candidate_id,
                label="VRU",
                control="control" in candidate_id,
                metrics=ModelMetrics(
                    precision=0.1,
                    recall=0.5,
                    f1=0.16,
                    average_precision=average_precision,
                    average_precision_ci=Interval(low=low, high=high),
                    roc_auc=0.62,
                ),
                confusion=Confusion(
                    true_positive=10,
                    false_positive=10,
                    true_negative=80,
                    false_negative=0,
                ),
                cv_average_precision=average_precision - 0.01,
                duplicate_of=(
                    "vru-decision_tree-smote-unweighted"
                    if candidate_id == "vru-decision_tree-smote-balanced"
                    else None
                ),
                near_duplicate_of=(),
                max_probability_delta=0.0,
                importance={
                    "OCC_HOUR": 0.30,
                    "OCC_DOW": 0.25,
                    "OCC_MONTH": 0.02,
                    "LAT_WGS84": 0.25,
                    "LONG_WGS84": 0.18,
                },
                importance_by_column={"OCC_HOUR_sin": 0.15, "OCC_HOUR_cos": 0.15},
            ),
        )
    return Evaluation(
        test=LockedTest(
            rows=ROWS,
            sha256=SHA256,
            labels={"VRU": LabelSummary(positives=10, rate=0.1)},
        ),
        random_state=42,
        bootstrap=Bootstrap(draws=1000, seed=42, stratified=True),
        versions={"scikit_learn": "1.9.1", "imbalanced_learn": "0.14.2"},
        candidates=tuple(candidates),
    )


def test_comparison_report_states_what_the_measurement_shows() -> None:
    """The report is the graded evidence, so every claim in it must trace to the evaluation."""
    evaluation = _evaluation()
    validation = {
        candidate.id: candidate.cv_average_precision for candidate in evaluation.candidates
    }

    report = render_comparison(evaluation, validation)

    for candidate in evaluation.candidates:
        assert f"`{candidate.id}`" in report
    assert "## Recommendation" in report
    assert "`vru-decision_tree-smote-unweighted`" in report.split("## Recommendation")[1]
    assert "cannot separate them" in report
    assert "## Encoding ablation" in report
    assert "## Degenerate pairs" in report
    assert "identical" in report
    assert "## Feature importance" in report
    assert "`OCC_MONTH` (2.0%)" in report.split("below the 5% floor")[1]
    assert f"sha256 `{SHA256}`" in report


def test_comparison_report_is_reproducible() -> None:
    """A rerun that changes no score must not churn the committed report."""
    evaluation = _evaluation()
    validation = {
        candidate.id: candidate.cv_average_precision for candidate in evaluation.candidates
    }

    assert render_comparison(evaluation, validation) == render_comparison(evaluation, validation)


def test_confusion_figure_is_written(tmp_path: Path) -> None:
    """The confusion matrix has to be a file, not a screenshot in a document."""
    path = tmp_path / "confusion.png"

    render_confusion(
        path,
        Confusion(true_positive=10, false_positive=10, true_negative=80, false_negative=0),
        title="VRU",
        positive="VRU",
        negative="not VRU",
    )

    assert path.stat().st_size > 0


def test_roc_figure_overlays_several_curves(tmp_path: Path) -> None:
    """An overlay is only useful if every curve it draws is labelled."""
    target = _target(500, 0.2)
    probabilities = _probabilities(target)
    false_positive, true_positive = roc_curve(target, probabilities)
    path = tmp_path / "roc.png"

    render_roc(
        path,
        [
            RocCurve("first", false_positive, true_positive, 0.6),
            RocCurve("second", false_positive, true_positive, 0.6),
        ],
        title="VRU",
    )

    assert path.stat().st_size > 0
    assert false_positive[0] == 0.0
    assert true_positive[-1] == 1.0
