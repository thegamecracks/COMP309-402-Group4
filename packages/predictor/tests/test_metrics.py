"""The metrics document's schema, the rules it reconciles with itself, and how it is read."""

from pathlib import Path
from typing import Any

import pytest
from comp309.predictor.artifacts import MODELS_DIR
from comp309.predictor.label import LABEL
from comp309.predictor.metrics import (
    METRICS_FILE,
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

MATRIX_ID = "vru-logistic_regression-smote-unweighted"
CONTROL_ID = "vru-logistic_regression-control-onehot"


def _record(**overrides: Any) -> CandidateRecord:
    """Build one valid matrix candidate, letting a test break one field at a time."""
    fields: dict[str, Any] = {
        "id": MATRIX_ID,
        "artifact": f"{MATRIX_ID}.pkl",
        "label": LABEL,
        "algorithm": "logistic_regression",
        "balance": "smote",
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
    }
    fields.update(overrides)
    return CandidateRecord(**fields)


def _control(**overrides: Any) -> CandidateRecord:
    """Build one valid control candidate, the one-hot half of the encoding ablation."""
    fields: dict[str, Any] = {
        "id": CONTROL_ID,
        "artifact": f"{CONTROL_ID}.pkl",
        "balance": "passthrough",
        "encoding": "onehot",
        "search_space": {"model__C": [1.0]},
        "search_iterations": 1,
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
    """The matrix row and the control are named differently, from the same derivation."""
    assert (
        candidate_id(
            LABEL,
            "logistic_regression",
            "smote",
            weighted=False,
            encoding="cyclic",
        )
        == MATRIX_ID
    )
    assert (
        candidate_id(
            LABEL,
            "logistic_regression",
            "passthrough",
            weighted=False,
            encoding="onehot",
        )
        == CONTROL_ID
    )


def test_a_control_is_the_no_resampling_candidate() -> None:
    """The role stage 6 reports is the balance the record was fitted with."""
    assert _record().control is False
    assert _control().control is True


def test_the_document_round_trips_through_json() -> None:
    """What stage 5 writes is what stage 6 validates, values and all."""
    document = _document(_record(), _control())

    assert Metrics.model_validate_json(document.model_dump_json()) == document


def test_a_record_rejects_a_key_the_schema_does_not_name() -> None:
    """The dropped ``served`` flag is a schema error rather than a silently kept key."""
    with pytest.raises(ValidationError, match="served"):
        _record(served=True)


def test_a_record_rejects_an_id_that_does_not_name_its_factors() -> None:
    """An id that disagrees with the factors would key the pickle under another name."""
    with pytest.raises(ValidationError, match="does not name its factors"):
        _record(id="vru-logistic_regression-smote-balanced", artifact="other.pkl")


def test_a_record_rejects_an_artifact_that_is_not_its_id() -> None:
    """Stage 6 loads the pickle the record names, so the two cannot disagree."""
    with pytest.raises(ValidationError, match="does not name"):
        _record(artifact="vru-logistic_regression-smote-unweighted-copy.pkl")


def test_a_record_rejects_a_control_that_weights_its_classes() -> None:
    """ADR 0004's control is no-resampling *and* unweighted, so both halves are checked."""
    with pytest.raises(ValidationError, match="weights its classes"):
        _control(class_weight="balanced")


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
