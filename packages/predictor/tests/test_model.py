"""The validation contract of ``ModelBundle``."""

from dataclasses import replace

import pytest
from comp309.predictor.model import ModelBundle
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
    bundle = _valid_bundle()

    assert bundle.features == ("OCC_HOUR", "LAT_WGS84", "LONG_WGS84")
    assert bundle.categories == {"OCC_HOUR": (0, 1, 23)}
    assert bundle.bounds == {"LAT_WGS84": (43.0, 44.0), "LONG_WGS84": (-80.0, -79.0)}
    assert bundle.nodes == ((43.5, -79.5),)


def test_duplicate_features_are_rejected() -> None:
    with pytest.raises(ValueError, match="features must be unique"):
        replace(_valid_bundle(), features=("OCC_HOUR", "OCC_HOUR", "LAT_WGS84"))


def test_a_feature_cannot_be_both_categorical_and_numeric() -> None:
    with pytest.raises(ValueError, match="both categorical and numeric"):
        replace(_valid_bundle(), bounds={"OCC_HOUR": (0.0, 23.0)})


def test_every_feature_needs_a_validation_rule() -> None:
    with pytest.raises(ValueError, match="no validation rule"):
        replace(_valid_bundle(), categories={})


def test_validation_rules_cannot_name_unknown_features() -> None:
    with pytest.raises(ValueError, match="unknown features"):
        replace(
            _valid_bundle(),
            categories={"OCC_HOUR": (0, 1, 23), "OCC_MONTH": ("January",)},
        )


def test_inverted_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="inverted"):
        replace(
            _valid_bundle(),
            bounds={"LAT_WGS84": (44.0, 43.0), "LONG_WGS84": (-80.0, -79.0)},
        )
