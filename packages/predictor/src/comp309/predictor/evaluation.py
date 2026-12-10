"""The evaluation stage's two artifacts: the report's data and the served registry.

Stage 6 measures every bundle on the locked test set once and publishes two documents
from that one measurement. ``evaluation.json`` is the stage's own record — every
candidate, the controls included, with confusion counts, bootstrap intervals,
degenerate pairs, and feature importances. ``manifest.json`` is the subset the API
serves, in the shape ``docs/build/api.md`` fixes. Both are written through the models
here and the API reads the manifest through the same ones, so the wire shape cannot
drift from the artifact it describes
(``docs/adr/0007-serve-every-candidate.md``).
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal, Self, get_args

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from comp309.predictor.figures import save
from comp309.predictor.model import FittedPipeline
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve as sklearn_roc_curve,
)

MANIFEST_FILE: Final = "manifest.json"
"""The registry the API serves, in the shape `docs/build/api.md` fixes."""

EVALUATION_FILE: Final = "evaluation.json"
"""Stage 6's own record of every candidate, including the ones the manifest omits."""

COMPARISON_FILE: Final = "comparison.md"
"""The measured report, generated from `EVALUATION_FILE` rather than hand-written."""

type Algorithm = Literal["logistic_regression", "decision_tree"]
type Balance = Literal["smote", "adasyn", "passthrough"]
type Encoding = Literal["onehot", "cyclic"]

ALGORITHMS: Final = get_args(Algorithm)
BALANCES: Final = get_args(Balance)
ENCODINGS: Final = get_args(Encoding)
"""The factor values the candidate ids name, in the order ADR 0004 lists them."""

type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]
type Probability = Annotated[float, Field(ge=0, le=1)]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]
type IndexArray = npt.NDArray[np.intp]

DECISION_THRESHOLD: Final = 0.5
"""The probability `POST /api/decisions` turns into a decision (`docs/build/api.md`)."""

CONFIDENCE: Final = 0.95
"""The share of the bootstrap distribution the published interval covers."""

MINIMUM_IMPORTANCE: Final = 0.05
"""The share below which the review flags an input as carrying little signal."""


class _Artifact(BaseModel):
    """An artifact document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Interval(_Artifact):
    """A bootstrap interval around one candidate's average precision."""

    low: Probability
    high: Probability

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"interval is inverted: ({self.low}, {self.high})")
        return self


class LabelSummary(_Artifact):
    """The positives and their share on the locked test set, per label."""

    positives: Count
    rate: Rate


class LockedTest(_Artifact):
    """The rows the scores describe, so a client can caption them without a second read."""

    rows: Count
    sha256: Sha256
    labels: dict[str, LabelSummary]

    @model_validator(mode="after")
    def _labels_reconcile(self) -> Self:
        if not self.labels:
            raise ValueError("test summary names no labels")
        for name, summary in self.labels.items():
            if summary.positives > self.rows:
                raise ValueError(f"{name} has {summary.positives} positives in {self.rows} rows")
            expected = summary.positives / self.rows if self.rows else 0.0
            if abs(summary.rate - expected) > 1e-6:
                raise ValueError(
                    f"{name} reports rate {summary.rate} for "
                    f"{summary.positives}/{self.rows} rows, which is {expected}",
                )
        return self


class ModelMetrics(_Artifact):
    """The scores `docs/build/modeling.md` fixes, measured at the served threshold."""

    precision: Rate
    recall: Rate
    f1: Rate
    average_precision: Rate
    average_precision_ci: Interval
    roc_auc: Rate


class Confusion(_Artifact):
    """The positive-class confusion matrix behind precision, recall, and F1."""

    true_positive: Count
    false_positive: Count
    true_negative: Count
    false_negative: Count

    @property
    def total(self) -> int:
        """The rows the matrix accounts for."""
        return self.true_positive + self.false_positive + self.true_negative + self.false_negative


class ManifestModel(_Artifact):
    """One candidate as `GET /api/models` reports it."""

    id: str
    label: str
    algorithm: Algorithm
    balance: Balance
    class_weight: Literal["balanced"] | None
    encoding: Encoding
    control: bool
    """Whether this is one of the two encoding-ablation candidates rather than a matrix row."""
    metrics: ModelMetrics

    @model_validator(mode="after")
    def _control_is_unbalanced(self) -> Self:
        if self.control and self.balance != "passthrough":
            raise ValueError(f"{self.id} is a control but balances with {self.balance!r}")
        if not self.control and self.balance == "passthrough":
            raise ValueError(f"{self.id} balances with passthrough but is not a control")
        return self


class Manifest(_Artifact):
    """The served registry: every candidate, ordered so two readers cannot disagree.

    Average precision is only comparable within a label, so the ordering groups by
    label and never interleaves the groups; within a group it sorts by test average
    precision descending. A client may re-sort, but the artifact, the report, and a
    `curl` then agree without a query parameter to keep in sync.
    """

    test: LockedTest
    models: tuple[ManifestModel, ...]

    @model_validator(mode="after")
    def _grouped_and_ranked(self) -> Self:
        ids = [model.id for model in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("manifest repeats a candidate id")

        groups: list[str] = []
        previous: dict[str, float] = {}
        for model in self.models:
            if model.label not in groups:
                groups.append(model.label)
            elif groups[-1] != model.label:
                raise ValueError(f"{model.id} is outside its {model.label} group")

            average_precision = model.metrics.average_precision
            if model.label in previous and average_precision > previous[model.label]:
                raise ValueError(
                    f"{model.id} scores {average_precision} after a lower {model.label} "
                    "average precision; the group must rank descending",
                )
            previous[model.label] = average_precision
        return self

    def group(self, label: str) -> tuple[ManifestModel, ...]:
        """Every candidate for one label, in the artifact's order."""
        return tuple(model for model in self.models if model.label == label)


class Bootstrap(_Artifact):
    """How the intervals were drawn, so a rerun can reproduce them."""

    draws: Annotated[int, Field(ge=1)]
    seed: int
    stratified: bool


class CandidateEvaluation(_Artifact):
    """One candidate's measurement, with the evidence behind its verdict."""

    id: str
    label: str
    control: bool
    metrics: ModelMetrics
    confusion: Confusion
    cv_average_precision: Rate
    """Stage 5's mean validation average precision, for the CV-to-test gap."""
    duplicate_of: str | None
    """The candidate whose test probabilities are bit-identical, if any."""
    near_duplicate_of: tuple[str, ...]
    """Candidates whose paired difference interval contains zero, if any."""
    max_probability_delta: Probability
    """The largest absolute probability difference from the nearest duplicate."""
    importance: dict[str, Rate]
    """Each input's share of the model's total importance, aggregated over its columns."""
    importance_by_column: dict[str, Rate]
    """The same shares before aggregation, in the encoder's output-column names."""


class Evaluation(_Artifact):
    """Stage 6's record of every candidate, from which the manifest and report are derived."""

    test: LockedTest
    random_state: int
    bootstrap: Bootstrap
    versions: dict[str, str]
    candidates: tuple[CandidateEvaluation, ...]

    @model_validator(mode="after")
    def _candidates_reconcile(self) -> Self:
        ids = [candidate.id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("evaluation repeats a candidate id")

        known = set(self.test.labels)
        for candidate in self.candidates:
            if candidate.label not in known:
                raise ValueError(f"{candidate.id} names unknown label {candidate.label!r}")
            if candidate.confusion.total != self.test.rows:
                raise ValueError(
                    f"{candidate.id} accounts for {candidate.confusion.total} of "
                    f"{self.test.rows} rows",
                )
            for name in (candidate.id, *candidate.near_duplicate_of):
                if name != candidate.id and name not in ids:
                    raise ValueError(f"{candidate.id} names unknown candidate {name!r}")
        return self


@dataclass(frozen=True)
class Degeneracy:
    """Whether a candidate repeats another one's function, and the evidence for it."""

    duplicate_of: str | None
    """The earlier candidate whose test probabilities are bit-identical, if any."""
    near_duplicate_of: tuple[str, ...]
    """Candidates whose paired difference interval contains zero, if any."""
    max_probability_delta: float
    """The largest absolute probability difference from the closest other candidate."""


def positive_probabilities(pipeline: FittedPipeline, features: pd.DataFrame) -> FloatArray:
    """Score rows through the fitted pipeline and return the positive class's probability."""
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=np.float64)
    positive = np.flatnonzero(np.asarray(pipeline.classes_) == 1)
    if positive.size != 1:
        raise ValueError(f"pipeline does not have exactly one positive class: {pipeline.classes_}")
    return probabilities[:, int(positive[0])]


def confusion_at(
    target: BoolArray,
    probabilities: FloatArray,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> Confusion:
    """Count the four cells at the threshold the API turns a probability into a decision."""
    predicted = probabilities >= threshold
    positive = target.astype(bool)
    return Confusion(
        true_positive=int(np.count_nonzero(predicted & positive)),
        false_positive=int(np.count_nonzero(predicted & ~positive)),
        true_negative=int(np.count_nonzero(~predicted & ~positive)),
        false_negative=int(np.count_nonzero(~predicted & positive)),
    )


def threshold_scores(
    target: BoolArray,
    probabilities: FloatArray,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> tuple[float, float, float]:
    """Return positive-class precision, recall, and F1 at the served threshold."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        target,
        probabilities >= threshold,
        average="binary",
        zero_division=0,
    )
    return float(precision), float(recall), float(f1)


def ranking_scores(target: BoolArray, probabilities: FloatArray) -> tuple[float, float]:
    """Return the threshold-free scores: average precision and ROC AUC."""
    return (
        float(average_precision_score(target, probabilities)),
        float(roc_auc_score(target, probabilities)),
    )


def draw_indices(
    target: BoolArray,
    *,
    draws: int,
    seed: int,
    stratified: bool,
) -> Iterator[IndexArray]:
    """Yield one resample of row positions per draw, reproducibly from ``seed``.

    Every candidate is scored on the same draw, which is what makes a difference
    between two candidates' scores meaningful. The draws come from a generator
    seeded once, so a worker that scores a single candidate regenerates the same
    sequence without the parent sharing 70k-row index arrays with it.

    A stratified draw resamples the positives and the negatives separately, so the
    observed class balance survives the resampling and the interval describes the
    distribution the service is scored on.
    """
    generator = np.random.default_rng(seed)
    positive = np.flatnonzero(target)
    negative = np.flatnonzero(~target)
    for _ in range(draws):
        if stratified:
            yield np.concatenate(
                (
                    generator.choice(positive, positive.size),
                    generator.choice(negative, negative.size),
                ),
            )
        else:
            yield generator.integers(0, target.size, target.size, dtype=np.intp)


def bootstrap_scores(
    target: BoolArray,
    probabilities: FloatArray,
    *,
    draws: int,
    seed: int,
    stratified: bool,
) -> FloatArray:
    """Return the average precision of ``draws`` resamples, paired across candidates."""
    return np.array(
        [
            average_precision_score(target[indices], probabilities[indices])
            for indices in draw_indices(target, draws=draws, seed=seed, stratified=stratified)
        ],
        dtype=np.float64,
    )


def interval(scores: FloatArray) -> Interval:
    """Return the percentile interval a bootstrap distribution supports."""
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(scores, [tail, 1 - tail])
    return Interval(low=float(low), high=float(high))


def degeneracy(
    probabilities: dict[str, FloatArray],
    scores: dict[str, FloatArray],
) -> dict[str, Degeneracy]:
    """Flag candidates that repeat another's function rather than adding a result.

    Two tiers, because resampling makes ``class_weight`` redundant in two different
    ways. A sampler that balances the classes exactly leaves ``class_weight`` as a
    no-op, so the pair fits the same function and scores bit-identically: that is
    ``duplicate_of``. A sampler that overshoots — ADASYN rounds its per-point sample
    counts — leaves a small reweighting, so the pair differs without differing
    measurably: that is ``near_duplicate_of``, and the paired difference interval is
    what decides it, not a threshold on the probability gap.
    """
    ids = list(probabilities)
    duplicates: dict[str, str] = {}
    for position, candidate in enumerate(ids):
        for earlier in ids[:position]:
            if np.array_equal(probabilities[candidate], probabilities[earlier]):
                duplicates[candidate] = earlier
                break

    tail = (1 - CONFIDENCE) / 2
    near: dict[str, set[str]] = {candidate: set() for candidate in ids}
    for position, first in enumerate(ids):
        for second in ids[position + 1 :]:
            if first in duplicates or second in duplicates:
                continue
            low, high = np.quantile(scores[first] - scores[second], [tail, 1 - tail])
            if low <= 0.0 <= high:
                near[first].add(second)
                near[second].add(first)

    verdicts: dict[str, Degeneracy] = {}
    for candidate in ids:
        deltas = [
            float(np.max(np.abs(probabilities[candidate] - probabilities[other])))
            for other in ids
            if other != candidate
        ]
        verdicts[candidate] = Degeneracy(
            duplicate_of=duplicates.get(candidate),
            near_duplicate_of=tuple(sorted(near[candidate])),
            max_probability_delta=min(deltas) if deltas else 0.0,
        )
    return verdicts


def importances(
    pipeline: FittedPipeline,
    inputs: Sequence[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Aggregate the fitted model's importances to the inputs and keep the column detail.

    The estimator is fitted on the encoder's output, so its ``feature_importances_`` or
    coefficients name encoded columns — ``OCC_HOUR_sin``, ``LAT_WGS84`` — and the
    review needs the share of each of the five inputs. The mapping comes from the
    encoder's own ``get_feature_names_out`` rather than from a hardcoded column order,
    so an encoding change moves both together.
    """
    encode = pipeline.named_steps["encode"]
    names = [str(name) for name in encode.get_feature_names_out()]
    values = _importance_values(pipeline.named_steps["model"], len(names))
    total = float(values.sum())
    if total <= 0:
        raise ValueError(f"{type(pipeline.named_steps['model']).__name__} reports no importance")

    shares = values / total
    by_column = {name: float(share) for name, share in zip(names, shares, strict=True)}
    by_input = dict.fromkeys(inputs, 0.0)
    for name, share in by_column.items():
        leaf = name.rsplit("__", maxsplit=1)[-1]
        match = next(
            (feature for feature in inputs if leaf == feature or leaf.startswith(f"{feature}_")),
            None,
        )
        if match is None:
            named = ", ".join(inputs)
            raise ValueError(f"encoded column {name!r} names none of the inputs: {named}")
        by_input[match] += share
    return by_input, by_column


def _importance_values(model: object, expected: int) -> FloatArray:
    """Read the fitted estimator's per-column importance, whichever form it reports."""
    fitted = getattr(model, "feature_importances_", None)
    if fitted is not None:
        values = np.asarray(fitted, dtype=np.float64)
    else:
        coefficients = getattr(model, "coef_", None)
        if coefficients is None:
            raise TypeError(f"{type(model).__name__} reports neither importances nor coefficients")
        values = np.abs(np.asarray(coefficients, dtype=np.float64)).ravel()
    if values.size != expected:
        raise ValueError(f"estimator reports {values.size} importances for {expected} columns")
    return values


@dataclass(frozen=True)
class RocCurve:
    """One candidate's curve, so an overlay can name what it draws."""

    name: str
    false_positive_rate: FloatArray
    true_positive_rate: FloatArray
    roc_auc: float


def roc_curve(target: BoolArray, probabilities: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return the false- and true-positive rates the curve is drawn from."""
    false_positive, true_positive, _ = sklearn_roc_curve(target, probabilities)
    return false_positive, true_positive


def render_confusion(
    path: Path,
    confusion: Confusion,
    *,
    title: str,
    positive: str,
    negative: str,
) -> Path:
    """Draw one candidate's positive-class confusion matrix at the served threshold."""
    counts = np.array(
        [
            [confusion.true_negative, confusion.false_positive],
            [confusion.false_negative, confusion.true_positive],
        ],
    )
    figure, axis = plt.subplots(figsize=(5.6, 5.0))
    axis.imshow(counts, cmap="Blues")
    axis.set_xticks([0, 1], [negative, positive])
    axis.set_yticks([0, 1], [negative, positive])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Observed")
    axis.set_title(title)
    for row in range(2):
        for column in range(2):
            value = counts[row, column]
            axis.text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                color="white" if value > counts.max() / 2 else "black",
            )
    return save(figure, path)


def render_roc(path: Path, curves: Sequence[RocCurve], *, title: str) -> Path:
    """Draw one or more ROC curves on one pair of axes, so they can be compared."""
    figure, axis = plt.subplots(figsize=(6.4, 5.6))
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="0.6", label="Chance")
    for curve in curves:
        axis.plot(
            curve.false_positive_rate,
            curve.true_positive_rate,
            linewidth=1.6,
            label=f"{curve.name} (AUC {curve.roc_auc:.3f})",
        )
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(title)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.legend(loc="lower right", fontsize=8, frameon=False)
    return save(figure, path)


def render_comparison(evaluation: Evaluation, validation: dict[str, float]) -> str:
    """Render the measured report from the evaluation and stage 5's validation scores.

    Every number in the report is computed from an artifact rather than typed, so a
    refit cannot leave the prose describing a matrix that no longer exists (C5). The
    interpretation lives in ``docs/build/modeling.md``; this file states what was
    measured and what the measurement cannot separate.
    """
    candidates = sorted(
        evaluation.candidates,
        key=lambda candidate: (candidate.label, -candidate.metrics.average_precision),
    )
    labels = list(evaluation.test.labels)
    sections = [
        "<!-- Generated by `uv run comp309-predictor evaluate`; do not edit by hand. -->",
        "",
        "# Model comparison",
        "",
        _test_caption(evaluation),
        "",
        _recommendation(candidates, labels),
        "",
        "## Matrix",
        "",
        "Average precision and ROC AUC are threshold-free; precision, recall, and F1 use",
        f"the {DECISION_THRESHOLD} threshold `POST /api/decisions` serves. `Gap` is the test",
        "score minus stage 5's mean validation score, so a large positive gap is a ranking",
        "that did not survive the locked set.",
        "",
    ]
    for label in labels:
        group = [candidate for candidate in candidates if candidate.label == label]
        if not group:
            continue
        sections.extend(
            [
                f"### {label}",
                "",
                _table(
                    (
                        "Candidate",
                        "CV AP",
                        "Test AP",
                        "95% interval",
                        "Gap",
                        "ROC AUC",
                        "Precision",
                        "Recall",
                        "F1",
                        "TP",
                        "FP",
                        "TN",
                        "FN",
                    ),
                    [
                        (
                            f"`{candidate.id}`",
                            f"{validation.get(candidate.id, float('nan')):.4f}",
                            f"{candidate.metrics.average_precision:.4f}",
                            _interval_text(candidate.metrics.average_precision_ci),
                            f"{_gap(candidate, validation):+.4f}",
                            f"{candidate.metrics.roc_auc:.4f}",
                            f"{candidate.metrics.precision:.4f}",
                            f"{candidate.metrics.recall:.4f}",
                            f"{candidate.metrics.f1:.4f}",
                            f"{candidate.confusion.true_positive:,}",
                            f"{candidate.confusion.false_positive:,}",
                            f"{candidate.confusion.true_negative:,}",
                            f"{candidate.confusion.false_negative:,}",
                        )
                        for candidate in group
                    ],
                ),
                "",
            ],
        )

    sections.extend(_ablation(candidates))
    sections.extend(_degeneracy(candidates))
    sections.extend(_importance(candidates, labels))
    sections.extend(_figures(candidates))
    return "\n".join(sections).rstrip("\n") + "\n"


def _test_caption(evaluation: Evaluation) -> str:
    rows = evaluation.test.rows
    labels = ", ".join(
        f"{name} {summary.positives:,} positive ({summary.rate:.4%})"
        for name, summary in evaluation.test.labels.items()
    )
    return (
        f"Measured on the locked test partition: {rows:,} rows, sha256 `{evaluation.test.sha256}`, "
        f"{labels}. Intervals are {CONFIDENCE:.0%} percentile intervals from "
        f"{evaluation.bootstrap.draws:,} stratified paired bootstrap draws seeded at "
        f"{evaluation.bootstrap.seed}. Fitted with scikit-learn "
        f"{evaluation.versions.get('scikit_learn', '?')} and imbalanced-learn "
        f"{evaluation.versions.get('imbalanced_learn', '?')}."
    )


def _recommendation(candidates: list[CandidateEvaluation], labels: list[str]) -> str:
    lines = ["## Recommendation", ""]
    for label in labels:
        group = [candidate for candidate in candidates if candidate.label == label]
        if not group:
            continue
        best = group[0]
        overlaps = [
            candidate
            for candidate in group[1:]
            if _overlaps(candidate.metrics.average_precision_ci, best.metrics.average_precision_ci)
        ]
        sentence = (
            f"For {label}, the highest test average precision is `{best.id}` at "
            f"{best.metrics.average_precision:.4f} "
            f"({_interval_text(best.metrics.average_precision_ci)})."
        )
        if overlaps:
            names = ", ".join(f"`{candidate.id}`" for candidate in overlaps)
            sentence += (
                f" Its interval overlaps {len(overlaps)} other candidate"
                f"{'s' if len(overlaps) != 1 else ''} — {names} — so the locked test set cannot "
                "separate them."
            )
        else:
            sentence += " No other candidate's interval overlaps it."
        lines.extend([sentence, ""])
    return "\n".join(lines).rstrip("\n")


def _ablation(candidates: list[CandidateEvaluation]) -> list[str]:
    controls = [candidate for candidate in candidates if candidate.control]
    if len(controls) < 2:
        return []
    return [
        "## Encoding ablation",
        "",
        "The two controls differ only in the time encoding, so the difference between them is",
        "the encoding's contribution and nothing else.",
        "",
        _table(
            ("Candidate", "Encoding", "Test AP", "95% interval", "ROC AUC"),
            [
                (
                    f"`{candidate.id}`",
                    candidate.id.rsplit("-", 1)[-1],
                    f"{candidate.metrics.average_precision:.4f}",
                    _interval_text(candidate.metrics.average_precision_ci),
                    f"{candidate.metrics.roc_auc:.4f}",
                )
                for candidate in controls
            ],
        ),
        "",
    ]


def _degeneracy(candidates: list[CandidateEvaluation]) -> list[str]:
    duplicates = [candidate for candidate in candidates if candidate.duplicate_of]
    near = [candidate for candidate in candidates if candidate.near_duplicate_of]
    lines = [
        "## Degenerate pairs",
        "",
        "Resampling can make `class_weight` redundant, so a pair of candidates can fit the same",
        "function twice. A bit-identical prediction vector means the sampler balanced the classes",
        "exactly and the weight setting was a no-op; a difference interval that contains zero",
        "means the pair differs without differing measurably. Neither is an independent result.",
        "",
    ]
    if not duplicates and not near:
        lines.extend(["No candidate repeats another's function.", ""])
        return lines
    rows = [
        (
            f"`{candidate.id}`",
            "identical",
            f"`{candidate.duplicate_of}`",
            f"{candidate.max_probability_delta:.2e}",
        )
        for candidate in duplicates
    ] + [
        (
            f"`{candidate.id}`",
            "indistinguishable",
            ", ".join(f"`{other}`" for other in candidate.near_duplicate_of),
            f"{candidate.max_probability_delta:.2e}",
        )
        for candidate in near
    ]
    lines.extend(
        [
            _table(("Candidate", "Tier", "With", "Closest delta"), rows),
            "",
        ],
    )
    return lines


def _importance(candidates: list[CandidateEvaluation], labels: list[str]) -> list[str]:
    inputs = list(candidates[0].importance) if candidates else []
    lines = [
        "## Feature importance",
        "",
        "Each input's share of the fitted model's total importance, aggregated over the",
        f"columns the encoder emits. An equal split across {len(inputs)} inputs would be",
        f"{1 / len(inputs):.1%} each, so a share well below that is an input carrying little",
        f"signal. A share under {MINIMUM_IMPORTANCE:.0%} is flagged as a candidate for removal",
        "in a later iteration.",
        "",
        "Shares are comparable within an encoding, not across one: the one-hot control spends",
        "24 columns on the hour where the cyclic encoding spends two, so a coefficient sum",
        "cannot be read as the same quantity in both rows.",
        "",
    ]
    for label in labels:
        group = [candidate for candidate in candidates if candidate.label == label]
        if not group:
            continue
        lines.extend(
            [
                f"### {label}",
                "",
                _table(
                    ("Candidate", *inputs),
                    [
                        (
                            f"`{candidate.id}`",
                            *[
                                f"{candidate.importance[name]:.1%}"
                                + (" ⚠" if candidate.importance[name] < MINIMUM_IMPORTANCE else "")
                                for name in inputs
                            ],
                        )
                        for candidate in group
                    ],
                ),
                "",
            ],
        )
    for label in labels:
        group = [candidate for candidate in candidates if candidate.label == label]
        if not group:
            continue
        best = group[0]
        weak = sorted(
            (
                (name, share)
                for name, share in best.importance.items()
                if share < MINIMUM_IMPORTANCE
            ),
            key=lambda item: item[1],
        )
        if weak:
            listed = ", ".join(f"`{name}` ({share:.1%})" for name, share in weak)
            lines.append(
                f"In the recommended candidate `{best.id}`, below the {MINIMUM_IMPORTANCE:.0%} "
                f"floor: {listed}.",
            )
        else:
            lines.append(
                f"No input falls below the {MINIMUM_IMPORTANCE:.0%} floor in the recommended "
                f"candidate `{best.id}`.",
            )
    lines.append("")
    return lines


def _figures(candidates: list[CandidateEvaluation]) -> list[str]:
    labels = list(dict.fromkeys(candidate.label for candidate in candidates))
    lines = [
        "## Figures",
        "",
        "Each candidate's confusion matrix and ROC curve is written to",
        "`figures/evaluate/<candidate>/{confusion,roc}.png`, which git ignores, so they are",
        "regenerated by the same run that writes this report. The overlays are what compare the",
        "matrix at a glance.",
        "",
    ]
    for label in labels:
        slug = label.lower()
        lines.append(
            f"- `figures/evaluate/roc-{slug}.png` — every {label} candidate",
        )
    if any(candidate.control for candidate in candidates):
        lines.append(
            "- `figures/evaluate/roc-control-ablation.png` — one-hot versus cyclic on the control",
        )
    lines.append("")
    return lines


def _interval_text(interval_: Interval) -> str:
    return f"{interval_.low:.4f} to {interval_.high:.4f}"


def _gap(candidate: CandidateEvaluation, validation: dict[str, float]) -> float:
    """Return how far the test score moved from stage 5's validation score."""
    return candidate.metrics.average_precision - validation.get(candidate.id, 0.0)


def _overlaps(left: Interval, right: Interval) -> bool:
    return left.low <= right.high and right.low <= left.high


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a markdown table with padded cells, so a rerun reproduces the same bytes."""
    widths = [
        max([len(header), *(len(row[column]) for row in rows)])
        for column, header in enumerate(headers)
    ]

    def line(cells: Sequence[str]) -> str:
        padded = (cell.ljust(width) for cell, width in zip(cells, widths, strict=True))
        return "| " + " | ".join(padded) + " |"

    separator = "| " + " | ".join("-" * max(3, width) for width in widths) + " |"
    return "\n".join([line(headers), separator, *(line(row) for row in rows)])
