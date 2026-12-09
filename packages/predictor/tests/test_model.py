"""The validation contract of ``ModelBundle``."""

from dataclasses import replace

import pytest
from comp309.predictor.model import ModelBundle
from imblearn.pipeline import Pipeline as ImblearnPipeline
from sklearn.pipeline import Pipeline


def _valid_bundle() -> ModelBundle:
    return ModelBundle(
        pipeline=Pipeline([]),
        features=("OCC_HOUR", "LAT_WGS84", "LONG_WGS84"),
        categories={"OCC_HOUR": (0, 1, 23)},
        bounds={"LAT_WGS84": (43.0, 44.0), "LONG_WGS84": (-80.0, -79.0)},
        nodes=((43.5, -79.5),),
    )


def test_bundle_keeps_the_training_order_and_validation_data() -> None:
    """Keep both: the API frames a row in ``features`` order and validates with the rest."""
    bundle = _valid_bundle()

    assert bundle.features == ("OCC_HOUR", "LAT_WGS84", "LONG_WGS84")
    assert bundle.categories == {"OCC_HOUR": (0, 1, 23)}
    assert bundle.bounds == {"LAT_WGS84": (43.0, 44.0), "LONG_WGS84": (-80.0, -79.0)}
    assert bundle.nodes == ((43.5, -79.5),)


def test_duplicate_features_are_rejected() -> None:
    """Reject a repeat, which would give the API's frame two columns of the same name."""
    with pytest.raises(ValueError, match="features must be unique"):
        replace(_valid_bundle(), features=("OCC_HOUR", "OCC_HOUR", "LAT_WGS84"))


def test_a_feature_cannot_be_both_categorical_and_numeric() -> None:
    """Hold one rule per feature, so a rejected request has one reason rather than two."""
    with pytest.raises(ValueError, match="both categorical and numeric"):
        replace(_valid_bundle(), bounds={"OCC_HOUR": (0.0, 23.0)})


def test_every_feature_needs_a_validation_rule() -> None:
    """Validate every input: an unruled feature would reach the pipeline unchecked."""
    with pytest.raises(ValueError, match="no validation rule"):
        replace(_valid_bundle(), categories={})


def test_validation_rules_cannot_name_unknown_features() -> None:
    """Catch a rule that names nothing the pipeline takes, which would be silently unused."""
    with pytest.raises(ValueError, match="unknown features"):
        replace(
            _valid_bundle(),
            categories={"OCC_HOUR": (0, 1, 23), "OCC_MONTH": ("January",)},
        )


def test_inverted_bounds_are_rejected() -> None:
    """Fail when the bundle is built, not on every request the inverted range would reject."""
    with pytest.raises(ValueError, match="inverted"):
        replace(
            _valid_bundle(),
            bounds={"LAT_WGS84": (44.0, 43.0), "LONG_WGS84": (-80.0, -79.0)},
        )


def test_bundle_accepts_a_sampler_pipeline() -> None:
    """The matrix stores imbalanced-learn's Pipeline when a balance step is present."""
    bundle = replace(_valid_bundle(), pipeline=ImblearnPipeline([]))

    assert isinstance(bundle.pipeline, ImblearnPipeline)
