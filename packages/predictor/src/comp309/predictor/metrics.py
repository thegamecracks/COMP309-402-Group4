"""The ``metrics.json`` document stage 5 publishes and stage 6 reads.

Stage 5 records one entry per candidate — the factors it was fitted with, the tuning
evidence, and its cross-validated scores — and stage 6 derives ``evaluation.json`` and
``manifest.json`` from that file. Every other artifact crosses its seam as a strict model
(``SplitStats``, ``Evaluation``, ``Manifest``), so this one does too: the document is
closed to keys the schema does not name and it reconciles with itself, so a misspelled
key is a schema error at the seam rather than a ``KeyError`` at report time.

The document is pydantic only. Both stages import it, so it carries no pandas, numpy, or
scikit-learn import of its own.

A **control** is the no-resampling, unweighted candidate: a fitted model, not a
``DummyClassifier`` baseline, and the reference the resampling gain and the one-hot versus
cyclic encoding ablation are read against (``docs/adr/0004``, ``docs/adr/0007``).
"""

from pathlib import Path
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    ValidationError,
    model_validator,
)

METRICS_FILE: Final = "metrics.json"
"""Stage 5's record of the candidate matrix, which stage 6 reads instead of refitting."""

RUN_TRAIN_HINT: Final = "Run `uv run comp309-predictor train` first."

type Algorithm = Literal["logistic_regression", "decision_tree"]
type Balance = Literal["smote", "adasyn", "passthrough"]
type Encoding = Literal["onehot", "cyclic"]
"""The factor values a candidate id names, in the order ADR 0004 lists them."""

type Count = Annotated[int, Field(ge=0)]
type Rate = Annotated[float, Field(ge=0, le=1)]
type Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class MetricsError(RuntimeError):
    """Stage 5's document is missing, unreadable, or describes another run."""


class _Document(BaseModel):
    """An artifact document: immutable, and closed to keys the schema does not name."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class CvScores(_Document):
    """The mean validation scores ``RandomizedSearchCV`` selected the parameters on."""

    average_precision: Rate
    roc_auc: Rate
    precision: Rate
    recall: Rate
    f1: Rate


class CandidateRecord(_Document):
    """One fitted candidate: the factors, the tuning evidence, and its validation scores."""

    id: str
    artifact: str
    label: str
    algorithm: Algorithm
    balance: Balance
    class_weight: Literal["balanced"] | None
    encoding: Encoding
    random_state: int
    search_space: dict[str, JsonValue]
    search_iterations: Annotated[int, Field(ge=1)]
    parameters: dict[str, JsonValue]
    sampling: dict[str, JsonValue] | None
    cv_scores: CvScores

    @property
    def control(self) -> bool:
        """Whether this is one of the no-resampling, unweighted controls."""
        return self.balance == "passthrough"

    @model_validator(mode="after")
    def _named_by_its_factors(self) -> Self:
        expected = candidate_id(
            self.label,
            self.algorithm,
            self.balance,
            weighted=self.class_weight is not None,
            encoding=self.encoding,
        )
        if self.id != expected:
            raise ValueError(f"id {self.id!r} does not name its factors; expected {expected!r}")
        if self.artifact != f"{self.id}.pkl":
            raise ValueError(f"artifact {self.artifact!r} does not name {self.id!r}")
        return self

    @model_validator(mode="after")
    def _factors_reconcile(self) -> Self:
        if self.control and self.class_weight is not None:
            raise ValueError(
                f"{self.id} is a control but weights its classes with {self.class_weight!r}",
            )
        if not self.control and self.encoding != "cyclic":
            raise ValueError(f"{self.id} resamples with {self.balance!r} but encodes one-hot")
        return self


class Execution(_Document):
    """The parallelism the fits ran under, so two runs can be compared (ADR 0006)."""

    n_jobs: Annotated[int, Field(ge=1)]
    blas_threads: Annotated[int, Field(ge=1)]


class Validation(_Document):
    """How the search scored each candidate on the training partition."""

    folds: Annotated[int, Field(ge=2)]
    refit_metric: str


class Metrics(_Document):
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
    balance: str,
    *,
    weighted: bool,
    encoding: str,
) -> str:
    """Return the stable id that names a candidate's factors.

    The id is the pickle's stem, the metrics entry's key, and the manifest's key, so one
    derivation serves all three: a control is named for its encoding rather than its
    sampler, and a matrix row names its sampler and whether it weights its classes.
    """
    if balance == "passthrough":
        return f"{label.lower()}-{algorithm}-control-{encoding}"
    weights = "balanced" if weighted else "unweighted"
    return f"{label.lower()}-{algorithm}-{balance}-{weights}"
