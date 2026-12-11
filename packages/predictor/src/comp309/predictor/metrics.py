"""The ``metrics.json`` document stage 5 publishes and stage 6 reads.

Stage 5 records one entry per candidate — the factors it was fitted with, the tuning
evidence, its cross-validated scores, and the decision threshold it serves at — and stage
6 derives ``evaluation.json`` and ``manifest.json`` from that file. Every other artifact
crosses its seam as a strict model (``SplitStats``, ``Evaluation``, ``Manifest``), so this
one does too: the document is closed to keys the schema does not name and it reconciles
with itself, so a misspelled key is a schema error at the seam rather than a ``KeyError``
at report time.

The document is pydantic only. Both stages import it, so it carries no pandas, numpy, or
scikit-learn import of its own.

A **tier** is how a candidate handles the class imbalance: ``smote`` and ``adasyn``
resample, ``weighted`` sets ``class_weight="balanced"`` on the estimator, and ``none``
does neither and is the baseline the other three are read against. Weights are never
paired with a sampler, because a sampler that balances the classes exactly makes
``class_weight="balanced"`` a no-op (``docs/adr/0008``).
"""

from pathlib import Path
from typing import Annotated, Final, Literal, Self

from comp309.predictor.artifacts import Artifact, Count, Rate, Sha256
from pydantic import Field, JsonValue, ValidationError, model_validator

__all__ = (
    "RESAMPLED_TIERS",
    "Algorithm",
    "CandidateRecord",
    "CvScores",
    "Encoding",
    "Execution",
    "Metrics",
    "MetricsError",
    "ThresholdObjective",
    "Tier",
    "Validation",
    "candidate_id",
    "read",
)

RUN_TRAIN_HINT: Final = "Run `uv run comp309-predictor train` first."

type Algorithm = Literal["logistic_regression", "decision_tree"]
type Tier = Literal["smote", "adasyn", "weighted", "none"]
type Encoding = Literal["onehot", "cyclic"]
"""The factor values a candidate id names, in the order ADR 0008 lists them."""

type ThresholdObjective = Literal["f1"]
"""What a candidate's cutoff maximizes; ADR 0010 fixes it at F1."""

RESAMPLED_TIERS: Final = ("smote", "adasyn")
"""The tiers that balance with a sampler, which is also the set that cannot weight."""


class MetricsError(RuntimeError):
    """Stage 5's document is missing, unreadable, or describes another run."""


class CvScores(Artifact):
    """The mean validation scores ``RandomizedSearchCV`` selected the parameters on."""

    average_precision: Rate
    roc_auc: Rate
    precision: Rate
    recall: Rate
    f1: Rate


class CandidateRecord(Artifact):
    """One fitted candidate: the factors, the tuning evidence, and its validation scores."""

    id: str
    artifact: str
    label: str
    algorithm: Algorithm
    tier: Tier
    class_weight: Literal["balanced"] | None
    encoding: Encoding
    random_state: int
    search_space: dict[str, JsonValue]
    search_iterations: Annotated[int, Field(ge=1)]
    parameters: dict[str, JsonValue]
    sampling: dict[str, JsonValue] | None
    cv_scores: CvScores
    threshold: Annotated[float, Field(ge=0, le=1)]
    """The probability at or above which the candidate calls a row positive."""
    threshold_objective: ThresholdObjective
    """What the cutoff was chosen to maximize, so a number never arrives unexplained."""
    threshold_folds: Annotated[int, Field(ge=2)]
    """The folds the out-of-fold cutoff was selected on; ADR 0010 keeps it off `test.*`."""

    @property
    def resampled(self) -> bool:
        """Whether this candidate balances its classes with a sampler."""
        return self.tier in RESAMPLED_TIERS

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
        if self.artifact != f"{self.id}.pkl":
            raise ValueError(f"artifact {self.artifact!r} does not name {self.id!r}")
        return self

    @model_validator(mode="after")
    def _factors_reconcile(self) -> Self:
        if self.tier == "weighted":
            if self.class_weight != "balanced":
                raise ValueError(
                    f"{self.id} weights its classes but records {self.class_weight!r}",
                )
        elif self.class_weight is not None:
            raise ValueError(
                f"{self.id} is a {self.tier!r} candidate but weights its classes "
                f"with {self.class_weight!r}",
            )
        if self.resampled and self.encoding != "cyclic":
            raise ValueError(f"{self.id} resamples with {self.tier!r} but encodes one-hot")
        return self


class Execution(Artifact):
    """The parallelism the fits ran under, so two runs can be compared (ADR 0006)."""

    n_jobs: Annotated[int, Field(ge=1)]
    blas_threads: Annotated[int, Field(ge=1)]


class Validation(Artifact):
    """How the search scored each candidate on the training partition."""

    folds: Annotated[int, Field(ge=2)]
    refit_metric: str


class Metrics(Artifact):
    """Stage 5's whole record: the split it fitted on, the run, and every candidate."""

    train_rows: Count
    train_sha256: Sha256
    random_state: int
    versions: dict[str, str]
    execution: Execution
    minimum_node_collisions: Count
    validation: Validation
    candidates: tuple[CandidateRecord, ...]

    @model_validator(mode="after")
    def _candidates_reconcile(self) -> Self:
        ids = [candidate.id for candidate in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("metrics repeats a candidate id")
        for candidate in self.candidates:
            if candidate.random_state != self.random_state:
                raise ValueError(
                    f"{candidate.id} was fitted with random_state {candidate.random_state}, "
                    f"not the document's {self.random_state}",
                )
        if self.validation.refit_metric not in CvScores.model_fields:
            named = ", ".join(CvScores.model_fields)
            raise ValueError(
                f"refit_metric {self.validation.refit_metric!r} names none of {named}",
            )
        for candidate in self.candidates:
            if candidate.threshold_folds != self.validation.folds:
                raise ValueError(
                    f"{candidate.id} selected its threshold on "
                    f"{candidate.threshold_folds} folds, not the document's "
                    f"{self.validation.folds}",
                )
        return self


def read(path: Path) -> Metrics:
    """Read and validate the metrics document at ``path``, or fail naming its repair."""
    if not path.is_file():
        raise MetricsError(f"{path} is missing. {RUN_TRAIN_HINT}")
    try:
        return Metrics.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise MetricsError(
            f"{path} is not a metrics document this stage can read. {RUN_TRAIN_HINT}",
        ) from error


def candidate_id(
    label: str,
    algorithm: str,
    tier: str,
    *,
    encoding: str,
) -> str:
    """Return the stable id that names a candidate's factors.

    The id is the pickle's stem, the metrics entry's key, and the manifest's key, so one
    derivation serves all three. A resampled or weighted candidate is named for its tier
    alone, because every one of them encodes cyclically; the ``none`` tier names its
    encoding too, because it is the only tier with two, the baseline and the one-hot half
    of the encoding ablation.
    """
    if tier == "none":
        return f"{label.lower()}-{algorithm}-none-{encoding}"
    return f"{label.lower()}-{algorithm}-{tier}"
