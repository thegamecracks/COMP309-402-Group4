"""The evaluation artifacts' schema, which both the stage and the API write through."""

import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.evaluation import (
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Evaluation,
    FloatArray,
    Floor,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
    ThresholdScores,
    ablation_pair,
    bootstrap_scores,
    confusion_at,
    degeneracy,
    draw_indices,
    floor_scores,
    importances,
    interval,
    positive_probabilities,
    ranking_scores,
    threshold_scores,
)
from comp309.predictor.metrics import Encoding, Tier, candidate_id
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
    label: str = "VRU",
    average_precision: float = 0.5,
    *,
    tier: Tier = "smote",
    encoding: Encoding = "cyclic",
) -> ManifestModel:
    return ManifestModel(
        id=candidate_id(label, "logistic_regression", tier, encoding=encoding),
        label=label,
        algorithm="logistic_regression",
        tier=tier,
        encoding=encoding,
        threshold=0.2,
        metrics=_metrics(average_precision),
    )


def _candidate(
    candidate_id: str,
    label: str = "VRU",
    *,
    true_positive: int = 10,
    true_negative: int | None = None,
    near_duplicate_of: tuple[str, ...] = (),
    tier: Tier = "smote",
    encoding: Encoding = "cyclic",
) -> CandidateEvaluation:
    return CandidateEvaluation(
        id=candidate_id,
        label=label,
        algorithm="logistic_regression",
        tier=tier,
        encoding=encoding,
        threshold=0.2,
        metrics=_metrics(),
        tuned=ThresholdScores(precision=0.2, recall=0.6, f1=0.3),
        confusion=Confusion(
            true_positive=true_positive,
            false_positive=10,
            true_negative=(ROWS - true_positive - 10 if true_negative is None else true_negative),
            false_negative=0,
        ),
        confusion_at_threshold=Confusion(
            true_positive=true_positive,
            false_positive=10,
            true_negative=(ROWS - true_positive - 10 if true_negative is None else true_negative),
            false_negative=0,
        ),
        floors=(Floor(precision=0.2, threshold=0.1, recall=0.9, flagged_rate=0.5),),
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
        Manifest(test=_test_summary(), models=(_model(), _model()))


def test_manifest_rejects_a_group_split_by_another_label() -> None:
    """Interleaving labels compares average precisions across different base rates."""
    models = (
        _model(),
        _model("BICYCLE"),
        _model(tier="adasyn", average_precision=0.4),
    )
    with pytest.raises(ValidationError, match="outside its VRU group"):
        Manifest(test=_test_summary(), models=models)


def test_manifest_rejects_an_ascending_group() -> None:
    """The order is what lets the client open on the best candidate without sorting."""
    models = (
        _model(tier="smote", average_precision=0.4),
        _model(tier="adasyn", average_precision=0.6),
    )
    with pytest.raises(ValidationError, match="must rank descending"):
        Manifest(test=_test_summary(), models=models)


def test_manifest_groups_candidates_in_ranked_order() -> None:
    """A well-formed registry keeps each label's candidates together and descending."""
    models = (
        _model(tier="smote", average_precision=0.6),
        _model(tier="adasyn", average_precision=0.4),
        _model("BICYCLE", average_precision=0.5),
    )
    manifest = Manifest(test=_test_summary(), models=models)

    assert [model.id for model in manifest.group("VRU")] == [
        "vru-logistic_regression-smote",
        "vru-logistic_regression-adasyn",
    ]
    assert [model.id for model in manifest.group("BICYCLE")] == [
        "bicycle-logistic_regression-smote",
    ]


def test_manifest_rejects_an_id_that_does_not_name_its_factors() -> None:
    """A client selects by id, so the registry cannot serve one that hides its tier."""
    with pytest.raises(ValidationError, match="does not name its factors"):
        ManifestModel(
            id="vru-logistic_regression-smote",
            label="VRU",
            algorithm="logistic_regression",
            tier="adasyn",
            encoding="cyclic",
            threshold=0.2,
            metrics=_metrics(),
        )


def test_ablation_pair_is_the_one_hot_candidate_and_its_cyclic_twin() -> None:
    """The pair is derived from the encoding, so the report cannot name a candidate twice."""
    onehot = _candidate("vru-logistic_regression-none-onehot", tier="none", encoding="onehot")
    cyclic = _candidate("vru-logistic_regression-none-cyclic", tier="none")
    other = _candidate("vru-logistic_regression-smote")

    assert ablation_pair([cyclic, onehot, other]) == (onehot, cyclic)


def test_ablation_pair_is_empty_without_a_one_hot_candidate() -> None:
    """A matrix that encodes everything cyclically has nothing to ablate."""
    assert ablation_pair([_candidate("vru-logistic_regression-smote")]) == ()


def test_evaluation_rejects_a_confusion_matrix_that_misses_rows() -> None:
    """Every scored row has one cell, so a matrix that loses rows is not a measurement."""
    with pytest.raises(ValidationError, match="accounts for"):
        Evaluation(
            test=_test_summary(),
            random_state=42,
            bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
            versions={"scikit_learn": "1.9.1"},
            candidates=(_candidate("vru-logistic_regression-smote", true_negative=50),),
        )


def test_evaluation_rejects_a_degeneracy_flag_for_an_unknown_candidate() -> None:
    """A flag naming an absent candidate is a stale artifact, not a finding."""
    with pytest.raises(ValidationError, match="unknown candidate"):
        Evaluation(
            test=_test_summary(),
            random_state=42,
            bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
            versions={"scikit_learn": "1.9.1"},
            candidates=(
                _candidate(
                    "vru-logistic_regression-smote",
                    near_duplicate_of=("vru-gone",),
                ),
            ),
        )


def test_evaluation_round_trips_through_json() -> None:
    """The stage writes JSON and the API reads it back, so the encoding must be lossless."""
    evaluation = Evaluation(
        test=_test_summary(),
        random_state=42,
        bootstrap=Bootstrap(draws=10, seed=42, stratified=True),
        versions={"scikit_learn": "1.9.1"},
        candidates=(
            _candidate("vru-logistic_regression-smote"),
            _candidate("vru-logistic_regression-adasyn"),
        ),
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


def test_a_precision_floor_keeps_the_widest_cutoff_that_reaches_it() -> None:
    """Recall falls as the cutoff rises, so the lowest cutoff clearing a floor is the best one."""
    target = np.array([True, True, False, False, False])
    probabilities = np.array([0.9, 0.8, 0.7, 0.2, 0.1])

    (floor,) = floor_scores(target, probabilities, [0.5])

    # 0.2 is the widest cutoff whose precision still clears 0.5: two true positives of four
    # predicted. Lower cutoffs add only negatives, and higher ones start dropping positives.
    assert floor.precision == 0.5
    assert floor.threshold == pytest.approx(0.2)
    assert floor.recall == pytest.approx(1.0)
    assert floor.flagged_rate == pytest.approx(0.8)


def test_an_unreachable_precision_floor_has_no_entry() -> None:
    """A policy no cutoff reaches is omitted rather than reported with a number."""
    target = np.array([False, True, False])
    probabilities = np.array([0.9, 0.8, 0.7])

    # The best any cutoff manages is 0.5: the top row is a false positive, and widening the
    # cutoff to catch the positive drags in a negative with it.
    assert floor_scores(target, probabilities, [0.9]) == ()


def test_a_precision_floor_needs_a_positive_row() -> None:
    """Recall is undefined with no positive class, so no floor can be measured."""
    with pytest.raises(ValueError, match="no positive rows"):
        floor_scores(np.array([False, False]), np.array([0.9, 0.1]), [0.5])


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


def test_evaluation_import_does_not_load_matplotlib() -> None:
    """The API imports this module for the wire schema, so it must not load the plotting stack.

    This has to be a subprocess. Pytest collects ``test_explore.py`` before running any
    test, and that module imports matplotlib at import time, so an in-process check would
    always see matplotlib already in ``sys.modules`` and could never fail. The probe
    imports the module in a fresh interpreter and names anything heavy it found, so a
    regression reports which import came back rather than only that the check failed.
    """
    probe = (
        "import sys; import comp309.predictor.evaluation; "
        "print(','.join(sorted({'matplotlib', 'comp309.predictor.report'} & set(sys.modules))))"
    )

    result = subprocess.run(  # noqa: S603 - fixed interpreter and a literal probe
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == "", f"evaluation imported {result.stdout.strip()}"
