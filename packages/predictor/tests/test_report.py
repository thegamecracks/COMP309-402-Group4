"""The stage 6 report's markdown and figures, rendered from a synthetic evaluation."""

from pathlib import Path

import numpy as np
from comp309.predictor.evaluation import (
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Evaluation,
    Floor,
    Interval,
    LabelSummary,
    LockedTest,
    ModelMetrics,
    ThresholdScores,
)
from comp309.predictor.metrics import Encoding, Tier
from comp309.predictor.report import (
    RocCurve,
    render_comparison,
    render_confusion,
    render_roc,
    roc_curve,
)

ROWS = 100
SHA256 = "a" * 64


def _evaluation() -> Evaluation:
    """Build a small matrix with an ablation pair and one degenerate pair, for the renderer."""
    metrics: dict[str, tuple[Tier, Encoding, float, float, float]] = {
        "vru-decision_tree-smote": ("smote", "cyclic", 0.30, 0.28, 0.32),
        "vru-decision_tree-adasyn": ("adasyn", "cyclic", 0.30, 0.28, 0.32),
        "vru-logistic_regression-weighted": ("weighted", "cyclic", 0.20, 0.18, 0.22),
        "vru-logistic_regression-none-onehot": ("none", "onehot", 0.22, 0.19, 0.25),
        "vru-logistic_regression-none-cyclic": ("none", "cyclic", 0.18, 0.15, 0.21),
    }
    candidates = []
    for candidate_id, (tier, encoding, average_precision, low, high) in metrics.items():
        candidates.append(
            CandidateEvaluation(
                id=candidate_id,
                label="VRU",
                algorithm=(
                    "decision_tree" if "decision_tree" in candidate_id else "logistic_regression"
                ),
                tier=tier,
                encoding=encoding,
                threshold=0.2,
                metrics=ModelMetrics(
                    precision=0.1,
                    recall=0.5,
                    f1=0.16,
                    average_precision=average_precision,
                    average_precision_ci=Interval(low=low, high=high),
                    roc_auc=0.62,
                ),
                tuned=ThresholdScores(precision=0.2, recall=0.6, f1=0.3),
                confusion=Confusion(
                    true_positive=10,
                    false_positive=10,
                    true_negative=80,
                    false_negative=0,
                ),
                confusion_at_threshold=Confusion(
                    true_positive=12,
                    false_positive=28,
                    true_negative=60,
                    false_negative=0,
                ),
                floors=(
                    Floor(precision=0.2, threshold=0.1, recall=0.9, flagged_rate=0.4),
                    Floor(precision=0.4, threshold=0.3, recall=0.6, flagged_rate=0.15),
                ),
                cv_average_precision=average_precision - 0.01,
                duplicate_of=(
                    "vru-decision_tree-smote"
                    if candidate_id == "vru-decision_tree-adasyn"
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
    assert "`vru-decision_tree-smote`" in report.split("## Recommendation")[1]
    assert "cannot separate them" in report
    assert "## Encoding ablation" in report
    assert "## Degenerate pairs" in report
    assert "identical" in report
    assert "## Feature importance" in report
    assert "`OCC_MONTH` (2.0%)" in report.split("below the 5% floor")[1]
    assert f"sha256 `{SHA256}`" in report


def test_comparison_report_shows_both_operating_points() -> None:
    """The report has to say what each cutoff costs, not only which cutoff was selected."""
    evaluation = _evaluation()

    report = render_comparison(evaluation, {})

    assert "| Threshold " in report
    assert "| Flagged " in report
    assert "At the 0.5 reference threshold:" in report
    assert "What a stricter policy costs" in report
    assert "Recall at 20.00%" in report
    assert "Cutoff at 40.00%" in report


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


def test_roc_curve_starts_at_zero_and_reaches_every_true_positive() -> None:
    """A curve that misses either endpoint cannot be compared to the chance diagonal."""
    target = np.array([True, True, False, False, False])
    probabilities = np.array([0.9, 0.4, 0.8, 0.1, 0.5])

    false_positive, true_positive = roc_curve(target, probabilities)

    assert false_positive[0] == 0.0
    assert true_positive[-1] == 1.0
    assert np.all(np.diff(false_positive) >= 0)
    assert np.all(np.diff(true_positive) >= 0)


def test_roc_figure_overlays_several_curves(tmp_path: Path) -> None:
    """An overlay is only useful if every curve it draws is labelled."""
    target = np.array([True, True, False, False, False])
    probabilities = np.array([0.9, 0.4, 0.8, 0.1, 0.5])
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
