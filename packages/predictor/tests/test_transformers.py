"""The custom transformers fit on training rows and transform held-out rows."""

import numpy as np
from comp309.predictor.transformers import CyclicTimeEncoder


def test_cyclic_time_encoder_transforms_held_out_time_values() -> None:
    """Encode a row whose hour, weekday, and month the fit never saw."""
    training = np.array([[0, 0, 0], [12, 2, 5], [6, 3, 8]], dtype=float)
    held_out = np.array([[23, 6, 11]], dtype=float)

    encoded = CyclicTimeEncoder().fit(training).transform(held_out)

    np.testing.assert_allclose(
        encoded,
        [
            [
                -0.258819045102521,
                0.965925826289068,
                -0.781831482468030,
                0.623489801858733,
                -0.500000000000000,
                0.866025403784438,
            ],
        ],
        rtol=1e-12,
    )


def test_cyclic_time_encoder_names_its_six_output_columns() -> None:
    """Name the sine and cosine pair for each of the three time inputs."""
    encoder = CyclicTimeEncoder().fit(np.array([[0, 0, 0]], dtype=float))

    names = encoder.get_feature_names_out()

    assert list(names) == [
        "OCC_HOUR_sin",
        "OCC_HOUR_cos",
        "OCC_DOW_sin",
        "OCC_DOW_cos",
        "OCC_MONTH_sin",
        "OCC_MONTH_cos",
    ]
