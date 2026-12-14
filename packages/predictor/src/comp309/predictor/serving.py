"""Load the registry the API serves: the manifest stage 6 writes and its bundles.

Stage 7 is the API, so this module is the seam between the artifacts and every
caller that scores a row. It owns what "the directory is servable" means: the
manifest names a pickle per candidate, no pickle is unnamed, every bundle was
fitted on the same matrix, and the rows a client is offered come from the split
those bundles were scored on. ``docs/build/api.md`` fixes the wire contract; this
module only loads it.
"""

import logging
import pickle
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
from comp309.predictor.artifacts import MANIFEST_FILE, MODELS_DIR, TEST_ROWS_FILE
from comp309.predictor.columns import COORDINATE_COLUMNS
from comp309.predictor.evaluation import (
    Manifest,
    ManifestModel,
    positive_probabilities,
)
from comp309.predictor.label import POSITIVE_NAMES
from comp309.predictor.model import ModelBundle, Node
from comp309.predictor.rows import TestRows, read_test_rows
from pydantic import BaseModel, ConfigDict

__all__ = (
    "SCHEMA_FIELDS",
    "MapBounds",
    "Registry",
    "RegistryError",
    "ServedModel",
    "load_bundles",
    "load_manifest",
    "load_registry",
    "load_test_rows",
    "validate_row",
)

log = logging.getLogger(__name__)

SCHEMA_FIELDS: Final = ("features", "categories", "bounds", "nodes")
"""The bundle fields every candidate must agree on, because they describe the matrix."""


class MapBounds(BaseModel):
    """The trained coordinate box, named by compass edge so a client cannot transpose it.

    The bundle holds the box as one ``(low, high)`` pair per coordinate column, which a
    reader has to know is ``(latitude, longitude)`` order to draw. Naming the four edges
    here is the same choice ``SnapNode`` makes for a single pair, one level up.
    """

    model_config = ConfigDict(frozen=True)

    south: float
    north: float
    west: float
    east: float


class RegistryError(RuntimeError):
    """The artifacts under ``models/`` do not describe one servable registry."""


@dataclass(frozen=True)
class ServedModel:
    """One manifest row paired with the fitted bundle it describes."""

    manifest: ManifestModel
    """The candidate as `GET /api/models` reports it."""
    bundle: ModelBundle
    """The fitted pipeline and the validation data that travel with it."""

    @property
    def id(self) -> str:
        """The candidate id, as the manifest names it."""
        return self.manifest.id

    @property
    def label(self) -> str:
        """The label the candidate predicts."""
        return self.manifest.label

    @property
    def threshold(self) -> float:
        """The cutoff this candidate turns a probability into a decision at (ADR 0010)."""
        return self.manifest.threshold

    def probability(self, row: Mapping[str, object]) -> float:
        """Score one row through the bundle's pipeline and return the positive class's share.

        The frame is built in the bundle's ``features`` order rather than the caller's,
        because that is the order the fitted pipeline saw during training.
        """
        frame = pd.DataFrame([{name: row[name] for name in self.bundle.features}])
        return float(positive_probabilities(self.bundle.pipeline, frame)[0])

    def decision(self, probability: float) -> str:
        """Name the decision at this candidate's served cutoff, in the label's vocabulary."""
        positive = POSITIVE_NAMES[self.label]
        return positive if probability >= self.threshold else f"not {positive}"


@dataclass(frozen=True)
class Registry:
    """Everything the API serves, loaded once per process."""

    manifest: Manifest
    test_rows: TestRows
    """The sample of the split the manifest scores, which the client's table offers."""
    models: tuple[ServedModel, ...]
    """Every served candidate, in the manifest's order."""

    def get(self, candidate_id: str) -> ServedModel | None:
        """Return the candidate with this id, or ``None`` when the manifest does not name it."""
        return next((model for model in self.models if model.id == candidate_id), None)

    @property
    def nodes(self) -> tuple[Node, ...]:
        """The training coordinate pairs a client may snap a click to."""
        return self.models[0].bundle.nodes

    @property
    def bounds(self) -> MapBounds:
        """The training bounding box a client may post a point inside (ADR 0003).

        Read from one bundle because ``_require_one_matrix`` refuses a directory whose
        bundles disagree about it, and ``_require_bounds`` refuses one that bounds no
        coordinates, so this property cannot fail.
        """
        (south, north), (west, east) = (
            self.models[0].bundle.bounds[name] for name in COORDINATE_COLUMNS
        )
        return MapBounds(south=south, north=north, west=west, east=east)

    @property
    def features(self) -> tuple[str, ...]:
        """The input fields, in training order, that every candidate accepts."""
        return self.models[0].bundle.features


def load_manifest(models_dir: Path = MODELS_DIR) -> Manifest:
    """Read the registry stage 6 writes.

    :raises FileNotFoundError: When stage 6 has not published a manifest.
    """
    return Manifest.model_validate_json((models_dir / MANIFEST_FILE).read_bytes())


def load_bundles(ids: Iterable[str], models_dir: Path = MODELS_DIR) -> dict[str, ModelBundle]:
    """Load one bundle per candidate id, refusing a directory that disagrees with them.

    :raises RegistryError: When a named pickle is missing, or the directory holds one
        that nothing names.
    """
    names = list(ids)
    present = {path.stem for path in models_dir.glob("*.pkl")}
    missing = sorted(set(names) - present)
    if missing:
        raise RegistryError(
            f"{models_dir}/ is missing {', '.join(missing)}. "
            "Run `uv run comp309-predictor train` to fit the matrix.",
        )
    unexpected = sorted(present - set(names))
    if unexpected:
        raise RegistryError(
            f"{models_dir}/ holds {', '.join(unexpected)}, which nothing names. "
            "Run `uv run comp309-predictor train` to replace the directory's contents.",
        )

    bundles: dict[str, ModelBundle] = {}
    for candidate_id in names:
        with (models_dir / f"{candidate_id}.pkl").open("rb") as handle:
            bundle = pickle.load(handle)  # noqa: S301 - our own artifact
        if not isinstance(bundle, ModelBundle):
            raise RegistryError(
                f"{candidate_id}.pkl holds {type(bundle).__name__}, not ModelBundle",
            )
        bundles[candidate_id] = bundle
    return bundles


def load_registry(models_dir: Path = MODELS_DIR) -> Registry | None:
    """Load the manifest, every bundle it names, and the rows it was scored on.

    A missing manifest is the state an unevaluated checkout is in, so it is reported
    as ``None`` rather than raised: the API answers ``503`` and a zero-model health
    check instead of crashing. Everything else — a named pickle that is missing or
    will not unpickle, bundles from more than one fit, or a row sample that is absent
    or describes another split — is a broken artifact and raises, because serving part
    of the registry would silently change what it means.
    """
    if not (models_dir / MANIFEST_FILE).is_file():
        log.warning(
            "Model manifest not found at %s; run `uv run comp309-predictor evaluate`.",
            models_dir / MANIFEST_FILE,
        )
        return None

    manifest = load_manifest(models_dir)
    test_rows = load_test_rows(models_dir, manifest)
    bundles = load_bundles((model.id for model in manifest.models), models_dir)
    models = tuple(ServedModel(model, bundles[model.id]) for model in manifest.models)
    _require_one_matrix(models)
    _require_bounds(models)
    _require_decision_names(models)
    log.debug("loaded %s bundles from %s/", len(models), models_dir)
    return Registry(manifest=manifest, test_rows=test_rows, models=models)


def load_test_rows(models_dir: Path, manifest: Manifest) -> TestRows:
    """Read the sample of the split the manifest scores.

    ``data/processed/`` is not shipped, so the rows a client is offered travel beside the
    manifest (``comp309.predictor.rows``). A manifest with no sample is incomplete rather
    than unbuilt — the matrix would be served while the table captioned by it stayed
    empty — and a sample whose ``test`` disagrees with the manifest's would offer rows from
    a partition the scores were never measured on.

    :raises RegistryError: When the sample is missing or describes another split.
    """
    path = models_dir / TEST_ROWS_FILE
    if not path.is_file():
        raise RegistryError(
            f"{path} is missing. Run `uv run comp309-predictor evaluate` to sample the split.",
        )
    rows = read_test_rows(path)
    if rows.test != manifest.test:
        raise RegistryError(
            f"{path} describes a different split than {models_dir / MANIFEST_FILE}; "
            "rerun `uv run comp309-predictor evaluate` to publish both together.",
        )
    return rows


def validate_row(bundle: ModelBundle, row: Mapping[str, object]) -> dict[str, str]:
    """Return the reasons this bundle cannot score the row, keyed by field.

    An empty result means the row is servable. The rules come from the bundle rather
    than a copy of them, so a retrain moves the accepted values with the model
    (`docs/build/api.md`): a category must be one the encoder was fitted on, and a
    coordinate must sit inside the training bounding box (ADR 0003), so a point the
    model never saw a neighbour of is refused rather than extrapolated.
    """
    errors: dict[str, str] = {}
    for name in bundle.features:
        if row.get(name) is None:
            errors[name] = "required"

    for name, accepted in bundle.categories.items():
        if name in errors:
            continue
        if row[name] not in accepted:
            listed = ", ".join(str(value) for value in accepted)
            errors[name] = f"must be one of {listed}"

    for name, (low, high) in bundle.bounds.items():
        if name in errors:
            continue
        value = row[name]
        # ``bool`` is an ``int``, and a JSON ``true`` must not become a coordinate.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors[name] = "must be a number"
            continue
        if not low <= value <= high:
            errors[name] = f"must be within {low:.6f} and {high:.6f}"
    return errors


def _require_one_matrix(models: Sequence[ServedModel]) -> None:
    """Refuse a directory whose bundles do not all describe the same training matrix."""
    if not models:
        raise RegistryError("the manifest serves no candidates")
    first = models[0]
    for model in models[1:]:
        for field in SCHEMA_FIELDS:
            if getattr(model.bundle, field) != getattr(first.bundle, field):
                raise RegistryError(
                    f"{model.id}.pkl disagrees with {first.id}.pkl on {field}; "
                    "the directory holds bundles from more than one fit.",
                )


def _require_bounds(models: Sequence[ServedModel]) -> None:
    """Refuse a bundle whose bounds do not describe both coordinate columns.

    ``Registry.bounds`` names the served box's edges from ``LAT_WGS84`` and ``LONG_WGS84``,
    so a bundle that bounds some other pair of features has no box to serve. Refusing it
    here keeps that out of every request that reads one: ``ModelBundle`` allows a bundle
    whose coordinates are categorical instead, which is how a feature-set change would
    arrive.
    """
    for model in models:
        missing = [name for name in COORDINATE_COLUMNS if name not in model.bundle.bounds]
        if missing:
            raise RegistryError(
                f"{model.id}.pkl does not bound {', '.join(missing)}; "
                "the registry has no trained box to serve.",
            )


def _require_decision_names(models: Sequence[ServedModel]) -> None:
    """Refuse a manifest label the decision vocabulary cannot name."""
    for model in models:
        if model.label not in POSITIVE_NAMES:
            known = ", ".join(sorted(POSITIVE_NAMES))
            raise RegistryError(
                f"{model.id} names label {model.label!r}, which has no decision name; "
                f"known labels are {known}.",
            )
