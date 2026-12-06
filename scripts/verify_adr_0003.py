"""Reproduce every numeric figure recorded in docs/adr/0003-coordinate-features.md.

Run with ``uv run python scripts/verify_adr_0003.py``. The script re-derives each figure from the
committed snapshot in ``data/raw/`` and compares it against the literal text used in the ADR. It
exits non-zero if anything disagrees, so a stale figure is a build failure rather than a
hand-typed number (C5).

The cleaning rule and the temporal split are ADR 0001's; the model fits differ from
``verify_adr_0001.py`` in two ways: `OCC_HOUR` is a feature here (ADR 0001's figures were fitted
without it, despite its Decision listing it), and the spatial encoding varies across the
comparisons below.

The 40x40 quantile-grid encoding tried during the decision is deliberately absent: its AUC moved
in the third decimal between runs, so it is not a figure the ADR can assert.
"""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier

RAW_DIR: Final = Path(__file__).resolve().parent.parent / "data" / "raw"

PARTICIPANTS: Final = ("AUTOMOBILE", "MOTORCYCLE", "PASSENGER", "BICYCLE", "PEDESTRIAN")

TIME: Final = ["hour", "dow", "month"]

HOOD: Final = ["hood"]

COORDS: Final = ["lat", "lon"]

# Every figure the ADR states, transcribed verbatim. Key -> the text as written.
CLAIMS: Final[dict[str, str]] = {
    # Shape of the location feature.
    "coords.pairs": "18,632",
    "coords.pairs_multi_hood": "2,233",
    "coords.lat_min": "43.58649",
    "coords.lat_max": "43.85316",
    "coords.lon_min": "-79.63925",
    "coords.lon_max": "-79.12204",
    "coords.test_pairs_in_train": "99.60%",
    # Logistic regression, temporal holdout.
    "lr.hood.vru": "0.658",
    "lr.hood.bike": "0.780",
    "lr.coords.vru": "0.623",
    "lr.coords.bike": "0.738",
    "lr.quad.vru": "0.628",
    "lr.quad.bike": "0.749",
    "lr.spline.vru": "0.644",
    "lr.spline.bike": "0.771",
    "lr.both.vru": "0.657",
    "lr.both.bike": "0.779",
    # Decision tree, depth 10, leaf 100.
    "tree.hood.vru": "0.555",
    "tree.hood.bike": "0.666",
    "tree.coords.vru": "0.640",
    "tree.coords.bike": "0.761",
    "tree.both.vru": "0.641",
    "tree.both.bike": "0.763",
    # The gain the coordinates hand the tree.
    "gain.tree.vru": "0.085",
    "gain.tree.bike": "0.095",
}


@dataclass(frozen=True)
class Score:
    """Held-out AUC for one label and one estimator."""

    auc: float


def _count(value: float) -> str:
    return f"{value:,.0f}"


def _share(value: float) -> str:
    return f"{value:.2f}%"


def _dec(value: float) -> str:
    return f"{value:.3f}"


def _coord(value: float) -> str:
    return f"{value:.5f}"


def _load() -> pd.DataFrame:
    matches = sorted(RAW_DIR.glob("Traffic_Collisions_Open_Data_*.csv*"))
    if len(matches) != 1:
        raise SystemExit(f"expected one collision file in {RAW_DIR}, found {len(matches)}")
    return pd.read_csv(matches[0], low_memory=False)


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply ADR 0001's exclusion rule, then derive the feature columns."""
    participants = raw.loc[:, list(PARTICIPANTS)]
    drop = (
        participants.isna().any(axis=1)
        | participants.eq("N/R").any(axis=1)
        | raw["NEIGHBOURHOOD_158"].eq("NSA")
        | raw["HOOD_158"].eq("NSA")
    )
    clean = raw.loc[~drop].copy()
    return pd.DataFrame(
        {
            "hour": clean["OCC_HOUR"],
            "dow": clean["OCC_DOW"].str.strip(),
            "month": clean["OCC_MONTH"],
            "hood": clean["NEIGHBOURHOOD_158"],
            "lat": clean["LAT_WGS84"],
            "lon": clean["LONG_WGS84"],
            "year": clean["OCC_YEAR"],
            "vru": clean["BICYCLE"].eq("YES") | clean["PEDESTRIAN"].eq("YES"),
            "bike": clean["BICYCLE"].eq("YES"),
        },
    )


def _encoder(spatial: str) -> ColumnTransformer:
    parts: list[tuple[str, object, list[str]]] = [
        ("time", OneHotEncoder(handle_unknown="ignore"), TIME),
    ]
    scaled = Pipeline([("scale", StandardScaler())])
    if spatial == "hood":
        parts.append(("hood", OneHotEncoder(handle_unknown="ignore"), HOOD))
    elif spatial == "coords":
        parts.append(("coords", scaled, COORDS))
    elif spatial == "quad":
        poly = Pipeline([("scale", StandardScaler()), ("poly", PolynomialFeatures(2))])
        parts.append(("coords", poly, COORDS))
    elif spatial == "spline":
        basis = SplineTransformer(n_knots=12, degree=3, include_bias=False)
        parts.append(("coords", Pipeline([("scale", StandardScaler()), ("basis", basis)]), COORDS))
    elif spatial == "both":
        parts.append(("hood", OneHotEncoder(handle_unknown="ignore"), HOOD))
        parts.append(("coords", scaled, COORDS))
    else:
        raise SystemExit(f"unknown spatial encoding {spatial!r}")
    return ColumnTransformer(parts)


def _logistic(spatial: str) -> Pipeline:
    return Pipeline([("encode", _encoder(spatial)), ("model", LogisticRegression(max_iter=1000))])


def _tree(spatial: str) -> Pipeline:
    estimator = DecisionTreeClassifier(max_depth=10, min_samples_leaf=100, random_state=0)
    return Pipeline([("encode", _encoder(spatial)), ("model", estimator)])


def _fit_score(pipeline: Pipeline, frame: pd.DataFrame, target: str) -> Score:
    train = frame["year"] <= 2024
    test = frame["year"] >= 2025
    pipeline.fit(frame.loc[train], frame.loc[train, target])
    probabilities = np.asarray(pipeline.predict_proba(frame.loc[test]))[:, 1]
    return Score(auc=float(roc_auc_score(frame.loc[test, target].to_numpy(), probabilities)))


def _coordinate_facts(frame: pd.DataFrame) -> dict[str, str]:
    pairs = frame.loc[:, COORDS].drop_duplicates()
    train_pairs = set(map(tuple, frame.loc[frame["year"] <= 2024, COORDS].to_numpy()))
    test_pairs = frame.loc[frame["year"] >= 2025, COORDS].to_numpy()
    seen = np.fromiter(
        (tuple(row) in train_pairs for row in test_pairs),
        dtype=bool,
        count=len(test_pairs),
    )
    hoods_per_pair = frame.groupby(COORDS)["hood"].nunique()
    return {
        "coords.pairs": _count(len(pairs)),
        "coords.pairs_multi_hood": _count(len(hoods_per_pair[hoods_per_pair > 1])),
        "coords.lat_min": _coord(float(frame["lat"].min())),
        "coords.lat_max": _coord(float(frame["lat"].max())),
        "coords.lon_min": _coord(float(frame["lon"].min())),
        "coords.lon_max": _coord(float(frame["lon"].max())),
        "coords.test_pairs_in_train": _share(seen.mean() * 100),
    }


def _model_facts(frame: pd.DataFrame) -> dict[str, str]:
    facts: dict[str, str] = {}
    for spatial in ("hood", "coords", "quad", "spline", "both"):
        for target in ("vru", "bike"):
            score = _fit_score(_logistic(spatial), frame, target)
            facts[f"lr.{spatial}.{target}"] = _dec(score.auc)
    for spatial in ("hood", "coords", "both"):
        for target in ("vru", "bike"):
            score = _fit_score(_tree(spatial), frame, target)
            facts[f"tree.{spatial}.{target}"] = _dec(score.auc)
    facts["gain.tree.vru"] = _dec(
        float(facts["tree.coords.vru"]) - float(facts["tree.hood.vru"]),
    )
    facts["gain.tree.bike"] = _dec(
        float(facts["tree.coords.bike"]) - float(facts["tree.hood.bike"]),
    )
    return facts


def _report(title: str, measurements: dict[str, str]) -> int:
    print(f"\n{title}")
    failures = 0
    for key, actual in measurements.items():
        expected = CLAIMS.get(key)
        if expected is None:
            raise SystemExit(f"no figure recorded in the ADR for measured key {key!r}")
        if actual == expected:
            print(f"  {key:<32} {actual:>12}  ok")
            continue
        failures += 1
        print(f"  {key:<32} {actual:>12}  FAIL (adr says {expected})")
    return failures


def main() -> None:
    """Re-derive every ADR 0003 figure and exit non-zero if one disagrees with the prose."""
    started = perf_counter()
    frame = _clean(_load())

    failures = 0
    failures += _report("Location feature", _coordinate_facts(frame))
    failures += _report("Models (temporal holdout)", _model_facts(frame))

    total = len(CLAIMS)
    elapsed = perf_counter() - started
    print(f"\n{total - failures}/{total} figures match the ADR ({elapsed:.1f}s)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
