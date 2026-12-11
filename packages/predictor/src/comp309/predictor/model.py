"""The artifact the API loads and the predictor stages write."""

from dataclasses import dataclass

from imblearn.pipeline import Pipeline as ImblearnPipeline
from sklearn.pipeline import Pipeline

__all__ = ("Bounds", "CategoryValue", "FittedPipeline", "ModelBundle", "Node")

type CategoryValue = str | int
"""A value accepted for a categorical feature (a month name, a day name, an hour)."""

type Bounds = tuple[float, float]
"""An inclusive ``(low, high)`` range for a numeric feature."""

type Node = tuple[float, float]
"""A snap node as ``(latitude, longitude)``, matching the client's map order."""

type FittedPipeline = Pipeline | ImblearnPipeline
"""A fitted scikit-learn pipeline, or imbalanced-learn's when a sampler is a step."""


@dataclass(frozen=True)
class ModelBundle:
    """Everything the API needs to validate and score one row."""

    pipeline: FittedPipeline
    """The fitted preprocessing-and-estimator pipeline, including any sampler."""
    features: tuple[str, ...]
    """The API's input fields in training order."""
    categories: dict[str, tuple[CategoryValue, ...]]
    """The accepted values for each categorical feature."""
    bounds: dict[str, Bounds]
    """The inclusive ``(low, high)`` range for each numeric feature."""
    nodes: tuple[Node, ...]
    """The training coordinate pairs a client may snap a click to, as `(latitude, longitude)``."""

    def __post_init__(self) -> None:
        if len(self.features) != len(set(self.features)):
            raise ValueError("features must be unique")

        categorical = set(self.categories)
        numeric = set(self.bounds)
        both = categorical & numeric
        if both:
            names = ", ".join(sorted(both))
            raise ValueError(f"features cannot be both categorical and numeric: {names}")

        missing = set(self.features) - categorical - numeric
        if missing:
            names = ", ".join(sorted(missing))
            raise ValueError(f"features have no validation rule: {names}")

        unknown = (categorical | numeric) - set(self.features)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"validation rules name unknown features: {names}")

        for name, (low, high) in self.bounds.items():
            if low > high:
                raise ValueError(f"bounds for {name!r} are inverted: ({low}, {high})")
