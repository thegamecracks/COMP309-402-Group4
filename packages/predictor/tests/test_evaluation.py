"""The evaluation artifacts' schema, which both the stage and the API write through."""

import pytest
from comp309.predictor.evaluation import (
    Balance,
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Encoding,
    Evaluation,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
)
from pydantic import ValidationError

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
