"""Stage 6's measurements: the evaluation record and the served registry.

Stage 6 measures every bundle on the locked test set once. ``evaluation.json`` is the
stage's own record — every candidate, the encoding ablation included, with confusion counts,
bootstrap intervals, degenerate pairs, and feature importances. ``manifest.json`` is the
subset the API serves, in the shape ``docs/build/api.md`` fixes. Both are written through
the models here and the API reads the manifest through the same ones, so the wire shape
cannot drift from the artifact it describes
(``docs/adr/0007-serve-every-candidate.md``).

The rendered report and the figures live in ``comp309.predictor.report``, which reads
these models; this module carries no matplotlib import, so the API can import the wire
schema without loading the plotting stack.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Annotated, Final, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from comp309.predictor.artifacts import (
    Artifact,
    Count,
    Rate,
    Sha256,
)
from comp309.predictor.metrics import Algorithm, Encoding, Tier, candidate_id
from comp309.predictor.model import FittedPipeline
from pydantic import Field, model_validator
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

__all__ = (
    "CONFIDENCE",
    "DECISION_THRESHOLD",
    "BoolArray",
    "Bootstrap",
    "CandidateEvaluation",
    "Confusion",
    "Degeneracy",
    "Evaluation",
    "FloatArray",
    "Floor",
    "IndexArray",
    "Interval",
    "LabelSummary",
    "LockedTest",
    "Manifest",
    "ManifestModel",
    "ModelMetrics",
    "Probability",
    "ThresholdScores",
    "ablation_pair",
    "bootstrap_scores",
    "confusion_at",
    "degeneracy",
    "draw_indices",
    "floor_scores",
    "importances",
    "interval",
    "positive_probabilities",
    "ranking_scores",
    "threshold_scores",
)

type Probability = Annotated[float, Field(ge=0, le=1)]
type FloatArray = npt.NDArray[np.float64]
type BoolArray = npt.NDArray[np.bool_]
type IndexArray = npt.NDArray[np.intp]

DECISION_THRESHOLD: Final = 0.5
"""The reference threshold the baseline columns are measured at.

The API does not serve it: each candidate serves its own cutoff, selected on out-of-fold
predictions and published in the manifest (``docs/adr/0010-tune-the-served-threshold.md``).
The reference stays because the difference between the two operating points is the finding.
"""

CONFIDENCE: Final = 0.95
"""The share of the bootstrap distribution the published interval covers."""


class Interval(Artifact):
    """A bootstrap interval around one candidate's average precision."""

    low: Probability
    high: Probability

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.low > self.high:
            raise ValueError(f"interval is inverted: ({self.low}, {self.high})")
        return self


class LabelSummary(Artifact):
    """The positives and their share on the locked test set, per label."""

    positives: Count
    rate: Rate


class LockedTest(Artifact):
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


class ModelMetrics(Artifact):
    """The scores `docs/build/modeling.md` fixes, measured at the reference threshold."""

    precision: Rate
    recall: Rate
    f1: Rate
    average_precision: Rate
    average_precision_ci: Interval
    roc_auc: Rate


class Confusion(Artifact):
    """The positive-class confusion matrix behind precision, recall, and F1."""

    true_positive: Count
    false_positive: Count
    true_negative: Count
    false_negative: Count

    @property
    def total(self) -> int:
        """The rows the matrix accounts for."""
        return self.true_positive + self.false_positive + self.true_negative + self.false_negative


class ThresholdScores(Artifact):
    """The threshold-dependent scores at a candidate's served cutoff.

    Average precision and ROC AUC are threshold-free, so they are not repeated here: this
    artifact carries only the three scores that move with the operating point (ADR 0010).
    """

    precision: Rate
    recall: Rate
    f1: Rate


class Floor(Artifact):
    """The widest operating point a candidate has that keeps precision at or above a floor.

    A candidate that cannot reach the floor has no entry, so the report says a policy is
    out of reach rather than rendering a number no cutoff produces.
    """

    precision: Rate
    """The floor this entry reaches, so the table needs no second lookup."""
    threshold: Probability
    """The lowest cutoff that keeps precision at or above the floor."""
    recall: Rate
    """The recall at that cutoff."""
    flagged_rate: Rate
    """The share of rows that cutoff calls positive."""


class ManifestModel(Artifact):
    """One candidate as `GET /api/models` reports it."""

    id: str
    label: str
    algorithm: Algorithm
    tier: Tier
    encoding: Encoding
    threshold: Probability
    """The cutoff this candidate turns a probability into a decision at."""
    metrics: ModelMetrics

    @model_validator(mode="after")
    def _named_by_its_factors(self) -> Self:
        expected = candidate_id(
            self.label,
            self.algorithm,
            self.tier,
            encoding=self.encoding,
        )
        if self.id != expected:
            raise ValueError(f"id {self.id!r} does not name its factors; expected {expected!r}")
        return self


class Manifest(Artifact):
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


class Bootstrap(Artifact):
    """How the intervals were drawn, so a rerun can reproduce them."""

    draws: Annotated[int, Field(ge=1)]
    seed: int
    stratified: bool


class CandidateEvaluation(Artifact):
    """One candidate's measurement, with the evidence behind its verdict."""

    id: str
    label: str
    algorithm: Algorithm
    tier: Tier
    encoding: Encoding
    threshold: Probability
    """The cutoff stage 5 selected on out-of-fold predictions."""
    metrics: ModelMetrics
    """The reference measurement, at `DECISION_THRESHOLD`."""
    tuned: ThresholdScores
    """The same three scores at the served cutoff."""
    confusion: Confusion
    """The reference confusion matrix, at `DECISION_THRESHOLD`."""
    confusion_at_threshold: Confusion
    """The confusion matrix the API's decision reproduces."""
    floors: tuple[Floor, ...]
    """The precision floors this candidate reaches, and what each costs in recall."""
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


class Evaluation(Artifact):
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
            for confusion in (candidate.confusion, candidate.confusion_at_threshold):
                if confusion.total != self.test.rows:
                    raise ValueError(
                        f"{candidate.id} accounts for {confusion.total} of {self.test.rows} rows",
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


def ablation_pair(candidates: Sequence[CandidateEvaluation]) -> tuple[CandidateEvaluation, ...]:
    """Return the two candidates that differ only in the time encoding.

    One is the matrix's one-hot candidate and the other is the candidate sharing its
    label, algorithm, and tier. The pair is derived rather than named, so the report and
    the ablation figure cannot point at a candidate the matrix no longer contains; an
    empty tuple means there is nothing to compare.
    """
    onehot = [candidate for candidate in candidates if candidate.encoding != "cyclic"]
    if len(onehot) != 1:
        return ()
    (single,) = onehot
    twin = [
        candidate
        for candidate in candidates
        if candidate.encoding == "cyclic"
        and (candidate.label, candidate.algorithm, candidate.tier)
        == (single.label, single.algorithm, single.tier)
    ]
    if len(twin) != 1:
        return ()
    return (single, *twin)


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


def floor_scores(
    target: BoolArray,
    probabilities: FloatArray,
    floors: Sequence[float],
) -> tuple[Floor, ...]:
    """Return the recall each reachable precision floor costs, for one candidate.

    Recall falls as the cutoff rises, so the lowest cutoff whose precision still clears a
    floor is the one with the most recall there. A floor no cutoff reaches is omitted.

    :raises ValueError: When the rows carry no positive, because recall is undefined.
    """
    positive = target.astype(bool)
    positives = int(np.count_nonzero(positive))
    if positives == 0:
        raise ValueError("no positive rows to measure a precision floor against")

    order = np.argsort(probabilities, kind="stable")
    true_positive = np.cumsum(positive[order][::-1])[::-1]
    values, first = np.unique(probabilities[order], return_index=True)
    predicted = probabilities.size - first
    precision = true_positive[first] / predicted
    recall = true_positive[first] / positives

    reached: list[Floor] = []
    for floor in floors:
        hits = np.flatnonzero(precision >= floor)
        if hits.size == 0:
            continue
        chosen = int(hits[0])
        reached.append(
            Floor(
                precision=floor,
                threshold=float(values[chosen]),
                recall=float(recall[chosen]),
                flagged_rate=float(predicted[chosen] / probabilities.size),
            ),
        )
    return tuple(reached)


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

    A matrix can still fit the same function twice when two candidates differ only in a
    factor that turns out to be a no-op on the fitted rows. A pair whose test
    probabilities are bit-identical is ``duplicate_of``; a pair whose difference interval
    contains zero is ``near_duplicate_of``, and the interval decides that, not a threshold
    on the probability gap. Neither is an independent result.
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
