"""The metrics document's schema, the rules it reconciles with itself, and how it is read."""

from pathlib import Path
from typing import Any

import pytest
from comp309.predictor.artifacts import METRICS_FILE, MODELS_DIR
from comp309.predictor.label import LABEL
from comp309.predictor.metrics import (
    CandidateRecord,
    CvScores,
    Execution,
    Metrics,
    MetricsError,
    Validation,
    candidate_id,
    read,
)
from pydantic import ValidationError

RESAMPLED_ID = "vru-logistic_regression-smote"
BASELINE_ID = "vru-logistic_regression-none-cyclic"
ONEHOT_ID = "vru-logistic_regression-none-onehot"


def _record(**overrides: Any) -> CandidateRecord:
    """Build one valid resampled candidate, letting a test break one field at a time."""
    fields: dict[str, Any] = {
        "id": RESAMPLED_ID,
        "artifact": f"{RESAMPLED_ID}.pkl",
        "label": LABEL,
        "algorithm": "logistic_regression",
        "tier": "smote",
        "class_weight": None,
        "encoding": "cyclic",
        "random_state": 42,
        "search_space": {"model__C": [0.1, 1.0, 10.0]},
        "search_iterations": 3,
        "parameters": {"C": 1.0, "penalty": "deprecated"},
        "sampling": {"strategy": "auto", "neighbors": 5},
        "cv_scores": CvScores(
            average_precision=0.06,
            roc_auc=0.6,
            precision=0.06,
            recall=0.58,
            f1=0.11,
        ),
        "threshold": 0.184,
        "threshold_objective": "f1",
        "threshold_folds": 3,
    }
    fields.update(overrides)
    return CandidateRecord(**fields)


def _baseline(**overrides: Any) -> CandidateRecord:
    """Build one valid baseline candidate, the cyclic half of the encoding ablation."""
    fields: dict[str, Any] = {
        "id": BASELINE_ID,
        "artifact": f"{BASELINE_ID}.pkl",
        "tier": "none",
        "sampling": None,
    }
    fields.update(overrides)
    return _record(**fields)


def _onehot(**overrides: Any) -> CandidateRecord:
    """Build the one-hot half of the encoding ablation."""
    fields: dict[str, Any] = {
        "id": ONEHOT_ID,
        "artifact": f"{ONEHOT_ID}.pkl",
        "encoding": "onehot",
    }
    fields.update(overrides)
    return _baseline(**fields)


def _weighted(**overrides: Any) -> CandidateRecord:
    """Build one valid weighting candidate: no sampler, and the estimator reweights."""
    fields: dict[str, Any] = {
        "id": "vru-logistic_regression-weighted",
        "artifact": "vru-logistic_regression-weighted.pkl",
        "tier": "weighted",
        "class_weight": "balanced",
        "sampling": None,
    }
    fields.update(overrides)
    return _record(**fields)


def _document(*candidates: CandidateRecord) -> Metrics:
    """Wrap candidates in a valid document, or one valid candidate when none is given."""
    return Metrics(
        train_rows=540,
        train_sha256="b" * 64,
        random_state=42,
        versions={"scikit_learn": "1.9.1", "imbalanced_learn": "0.14.2"},
        execution=Execution(n_jobs=1, blas_threads=1),
        minimum_node_collisions=3,
        validation=Validation(folds=3, refit_metric="average_precision"),
        candidates=candidates or (_record(),),
    )


def test_candidate_id_names_the_factors_that_separate_the_candidates() -> None:
    """A tier cell is named for its tier; the baseline also names its encoding."""
    assert (
        candidate_id(
            LABEL,
            "logistic_regression",
            "smote",
            encoding="cyclic",
        )
        == RESAMPLED_ID
    )
    assert (
        candidate_id(
            LABEL,
            "logistic_regression",
            "none",
            encoding="cyclic",
        )
        == BASELINE_ID
    )
    assert (
        candidate_id(
            LABEL,
            "logistic_regression",
            "none",
            encoding="onehot",
        )
        == ONEHOT_ID
    )


def test_resampled_is_the_tier_that_balances_with_a_sampler() -> None:
    """The property stage 6 and the pipeline class both branch on."""
    assert _record().resampled is True
    assert _weighted().resampled is False
    assert _baseline().resampled is False


def test_the_document_round_trips_through_json() -> None:
    """What stage 5 writes is what stage 6 validates, values and all."""
    document = _document(_record(), _weighted(), _baseline(), _onehot())

    assert Metrics.model_validate_json(document.model_dump_json()) == document


def test_a_record_rejects_a_key_the_schema_does_not_name() -> None:
    """The dropped ``served`` flag is a schema error rather than a silently kept key."""
    with pytest.raises(ValidationError, match="served"):
        _record(served=True)


def test_a_record_rejects_an_id_that_does_not_name_its_factors() -> None:
    """An id that disagrees with the factors would key the pickle under another name."""
    with pytest.raises(ValidationError, match="does not name its factors"):
        _record(id="vru-logistic_regression-adasyn", artifact="other.pkl")


def test_a_record_rejects_an_artifact_that_is_not_its_id() -> None:
    """Stage 6 loads the pickle the record names, so the two cannot disagree."""
    with pytest.raises(ValidationError, match="does not name"):
        _record(artifact="vru-logistic_regression-smote-copy.pkl")


def test_a_record_rejects_weights_paired_with_a_sampler() -> None:
    """ADR 0008 keeps the two apart, because SMOTE makes the weights a no-op."""
    with pytest.raises(ValidationError, match="weights its classes"):
        _record(class_weight="balanced")


def test_a_record_rejects_a_weighting_candidate_without_weights() -> None:
    """The other half of the same rule: the tier and the estimator cannot disagree."""
    with pytest.raises(ValidationError, match="records None"):
        _weighted(class_weight=None)


def test_a_record_rejects_a_resampled_candidate_in_the_onehot_encoding() -> None:
    """The matrix resamples the cyclic encoding, so the two factors cannot drift apart."""
    with pytest.raises(ValidationError, match="encodes one-hot"):
        _record(encoding="onehot")


def test_cv_scores_rejects_a_score_outside_zero_one() -> None:
    """A score is a rate; anything else is a number no metric produces."""
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        CvScores(
            average_precision=0.06,
            roc_auc=0.6,
            precision=1.5,
            recall=0.58,
            f1=0.11,
        )


def test_a_record_rejects_a_threshold_outside_the_unit_interval() -> None:
    """A cutoff is a probability, so a number outside [0, 1] names no operating point."""
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        _record(threshold=1.5)


def test_a_record_rejects_an_objective_the_scan_does_not_maximize() -> None:
    """The objective is recorded rather than assumed, so an unnamed one is a schema error."""
    with pytest.raises(ValidationError, match="threshold_objective"):
        _record(threshold_objective="accuracy")


def test_a_record_rejects_a_single_fold_threshold() -> None:
    """One fold is not out-of-fold: the cutoff would be measured on rows it was fitted on."""
    with pytest.raises(ValidationError, match="greater than or equal to 2"):
        _record(threshold_folds=1)


def test_the_document_rejects_a_threshold_selected_on_other_folds() -> None:
    """The cutoff and the validation scores beside it must describe one fold split."""
    with pytest.raises(ValidationError, match="not the document's"):
        _document(_record(threshold_folds=5))


def test_the_document_rejects_a_repeated_candidate() -> None:
    """Two entries under one id would make one candidate's score depend on read order."""
    with pytest.raises(ValidationError, match="repeats a candidate id"):
        _document(_record(), _record())


def test_the_document_rejects_a_candidate_fitted_with_another_seed() -> None:
    """A candidate fitted under a different seed is not the run the document describes."""
    with pytest.raises(ValidationError, match="random_state"):
        _document(_record(random_state=7))


def test_the_document_rejects_a_refit_metric_the_scores_do_not_carry() -> None:
    """The metric the search refit on has to be one the record reports."""
    document = _document()
    with pytest.raises(ValidationError, match="names none of"):
        Metrics(
            **document.model_dump(exclude={"validation"}),
            validation=Validation(folds=3, refit_metric="accuracy"),
        )


def test_read_rejects_a_missing_document(tmp_path: Path) -> None:
    """A missing file names the stage that writes it rather than raising a bare OSError."""
    with pytest.raises(MetricsError, match="is missing"):
        read(tmp_path / METRICS_FILE)


def test_read_rejects_a_document_that_does_not_validate(tmp_path: Path) -> None:
    """A record from another schema is a repair to run, not a traceback."""
    path = tmp_path / METRICS_FILE
    path.write_text('{"candidates": []}\n', encoding="utf-8")

    with pytest.raises(MetricsError, match="not a metrics document"):
        read(path)


def test_the_committed_metrics_document_validates() -> None:
    """A schema change that forgets to migrate the artifact fails here, not at stage 6."""
    document = read(MODELS_DIR / METRICS_FILE)

    assert document.candidates
