"""Reproduce every numeric figure recorded in docs/adr/0001-dataset-selection.md.

Run with ``uv run python scripts/verify_adr_0001.py``. The script re-derives each
figure from the committed files in ``data/raw/`` and compares it against the
literal text used in the ADR. It exits non-zero if anything disagrees, so a stale
figure is a build failure rather than a hand-typed number (C5).

The raw files may be committed plain or gzipped; both are resolved by glob.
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
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RAW_DIR: Final = Path(__file__).resolve().parent.parent / "data" / "raw"

PARTICIPANTS: Final = ("AUTOMOBILE", "MOTORCYCLE", "PASSENGER", "BICYCLE", "PEDESTRIAN")

CATEGORICAL: Final = ["dow", "month", "hood"]

OUTCOME_HINTS: Final = (
    "RECOVER",
    "CLEAR",
    "STATUS",
    "OUTCOME",
    "DISPOSITION",
    "ARREST",
    "CHARGE",
    "CONVICT",
)

# Every figure the ADR states, transcribed verbatim. Key -> the text as written.
CLAIMS: Final[dict[str, str]] = {
    # Auto Theft, rejected for having no label.
    "auto.rows": "82,746",
    "auto.columns": "31",
    "auto.distinct_rows": "74,604",
    "auto.constant_columns": "4",
    "auto.outcome_columns": "0",
    "auto.hood_140_158_disagree": "20.2%",
    # Traffic Collisions, shape of the file.
    "coll.rows": "841,092",
    "coll.columns": "23",
    "coll.duplicate_rows": "0",
    "coll.occ_date_min": "2014-01-01",
    "coll.occ_date_max": "2026-09-30",
    # Exclusions and the resulting training set.
    "clean.null_participant_rows": "4",
    "clean.nr_rows": "6,642",
    "clean.nsa_rows": "136,730",
    "clean.nsa_share": "16.3%",
    "clean.dropped_rows": "141,271",
    "clean.kept_rows": "699,821",
    "clean.vru_positive": "31,962",
    "clean.vru_share": "4.57%",
    "clean.bike_positive": "12,787",
    "clean.bike_share": "1.83%",
    "clean.train_rows": "600,350",
    "clean.test_rows": "99,471",
    "clean.years_with_empty_class": "0",
    "clean.neighbourhoods": "158",
    "clean.neighbourhoods_over_1000": "156",
    # Why N/R cannot be folded into the negative class.
    "raw.injury_share": "13.7%",
    "raw.nr_injury_share": "5.0%",
    # Base rates quoted in the considered-options table.
    "raw.ftr_positive": "17.4%",
    "raw.pd_positive": "70.9%",
    "raw.fatalities_rows": "695",
    "raw.fatalities_share": "0.08%",
    # Chosen models, temporal holdout.
    "model.vru.auc": "0.652",
    "model.vru.top_decile": "11.5%",
    "model.vru.lift": "2.44",
    "model.bike.auc": "0.780",
    "model.bike.top_decile": "8.30%",
    "model.bike.lift": "3.89",
    "model.bike.bottom_decile": "0.12%",
    "model.vru.tree_auc": "0.578",
    "model.bike.tree_auc": "0.665",
    # Rejected labels.
    "model.injury.auc": "0.553",
    "model.ftr.auc": "0.549",
    "model.pd.auc": "0.542",
    # Feature-combination ablation for BICYCLE.
    "ablation.hour": "0.538",
    "ablation.month": "0.665",
    "ablation.hood": "0.716",
    "ablation.month_hood": "0.778",
    # Descriptive figures behind criteria 5 and 6.
    "desc.bike_share_max": "9.37%",
    "desc.bike_share_max_hood": "Palmerston-Little Italy (80)",
    "desc.bike_share_min": "0.24%",
    "desc.bike_share_min_hood": "Parkwoods-O'Connor Hills (149)",
    "desc.ped_per_1000_at_04": "14.7",
    "desc.ped_per_1000_at_21": "45.6",
    "desc.injury_given_pedestrian": "79.9%",
    "desc.injury_given_bicycle": "74.3%",
}


@dataclass(frozen=True)
class Score:
    """Held-out performance for one label and one estimator."""

    auc: float
    top_decile: float
    lift: float
    bottom_decile: float


def _count(value: float) -> str:
    return f"{value:,.0f}"


def _share(value: float) -> str:
    return f"{value:.2f}%"


def _share1(value: float) -> str:
    return f"{value:.1f}%"


def _dec(value: float) -> str:
    return f"{value:.3f}"


def _one_dp(value: float) -> str:
    return f"{value:.1f}"


def _ratio(value: float) -> str:
    return f"{value:.2f}"


def _load(pattern: str) -> pd.DataFrame:
    matches = sorted(RAW_DIR.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(
            f"expected exactly one file matching {pattern!r} in {RAW_DIR}, found {len(matches)}",
        )
    return pd.read_csv(matches[0], low_memory=False)


def _clean(raw: pd.DataFrame) -> pd.DataFrame:
    participants = raw.loc[:, list(PARTICIPANTS)]
    drop = (
        participants.isna().any(axis=1)
        | participants.eq("N/R").any(axis=1)
        | raw["NEIGHBOURHOOD_158"].eq("NSA")
        | raw["HOOD_158"].eq("NSA")
    )
    return raw.loc[~drop].copy()


def _vru(frame: pd.DataFrame) -> pd.Series:
    return frame["BICYCLE"].eq("YES") | frame["PEDESTRIAN"].eq("YES")


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour": frame["OCC_HOUR"],
            "dow": frame["OCC_DOW"].str.strip(),
            "month": frame["OCC_MONTH"],
            "hood": frame["NEIGHBOURHOOD_158"],
        },
    )


def _pipeline(
    estimator: LogisticRegression | DecisionTreeClassifier,
    categorical: list[str],
) -> Pipeline:
    encoder = ColumnTransformer(
        [("onehot", OneHotEncoder(handle_unknown="ignore"), list(categorical))],
        remainder="passthrough",
    )
    return Pipeline([("encode", encoder), ("model", estimator)])


def _fit_score(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    train: pd.Series,
    test: pd.Series,
) -> Score:
    pipeline.fit(features.loc[train], target.loc[train])
    probabilities = np.asarray(pipeline.predict_proba(features.loc[test]))[:, 1]
    truth = target.loc[test].to_numpy()
    decile = int(len(probabilities) * 0.1)
    ranked = np.argsort(-probabilities)
    top = float(truth[ranked[:decile]].mean())
    return Score(
        auc=float(roc_auc_score(truth, probabilities)),
        top_decile=top,
        lift=top / float(truth.mean()),
        bottom_decile=float(truth[ranked[-decile:]].mean()),
    )


def _logistic(categorical: list[str]) -> Pipeline:
    return _pipeline(LogisticRegression(max_iter=1000), categorical)


def _tree(categorical: list[str]) -> Pipeline:
    estimator = DecisionTreeClassifier(max_depth=10, min_samples_leaf=100, random_state=0)
    return _pipeline(estimator, categorical)


def _auto_theft_facts(auto: pd.DataFrame) -> dict[str, str]:
    identity = [column for column in auto.columns if column != "OBJECTID"]
    constant = [c for c in auto.columns if auto[c].drop_duplicates().size <= 1]
    outcome = [c for c in auto.columns if any(h in c.upper() for h in OUTCOME_HINTS)]
    return {
        "auto.rows": _count(len(auto)),
        "auto.columns": _count(len(auto.columns)),
        "auto.distinct_rows": _count(len(auto.drop_duplicates(subset=identity))),
        "auto.constant_columns": _count(len(constant)),
        "auto.outcome_columns": _count(len(outcome)),
        "auto.hood_140_158_disagree": f"{(auto['HOOD_140'] != auto['HOOD_158']).mean() * 100:.1f}%",
    }


def _collision_facts(raw: pd.DataFrame) -> dict[str, str]:
    occurred = pd.to_datetime(raw["OCC_DATE"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    identity = [column for column in raw.columns if column != "OBJECTID"]
    return {
        "coll.rows": _count(len(raw)),
        "coll.columns": _count(len(raw.columns)),
        "coll.duplicate_rows": _count(len(raw) - len(raw.drop_duplicates(subset=identity))),
        "coll.occ_date_min": occurred.min().date().isoformat(),
        "coll.occ_date_max": occurred.max().date().isoformat(),
    }


def _cleaning_facts(raw: pd.DataFrame, clean: pd.DataFrame) -> dict[str, str]:
    participants = raw.loc[:, list(PARTICIPANTS)]
    nulls = participants.isna().any(axis=1)
    unknown = participants.eq("N/R").any(axis=1)
    unlocated = raw["NEIGHBOURHOOD_158"].eq("NSA") | raw["HOOD_158"].eq("NSA")
    drop = nulls | unknown | unlocated
    vru = _vru(clean)
    bike = clean["BICYCLE"].eq("YES")
    per_year = clean.assign(vru=vru).groupby("OCC_YEAR")["vru"].agg(["sum", "size"])
    return {
        "clean.null_participant_rows": _count(int(nulls.sum())),
        "clean.nr_rows": _count(int(unknown.sum())),
        "clean.nsa_rows": _count(int(unlocated.sum())),
        "clean.nsa_share": f"{unlocated.mean() * 100:.1f}%",
        "clean.dropped_rows": _count(int(drop.sum())),
        "clean.kept_rows": _count(len(clean)),
        "clean.vru_positive": _count(int(vru.sum())),
        "clean.vru_share": _share(vru.mean() * 100),
        "clean.bike_positive": _count(int(bike.sum())),
        "clean.bike_share": _share(bike.mean() * 100),
        "clean.train_rows": _count(int((clean["OCC_YEAR"] <= 2024).sum())),
        "clean.test_rows": _count(int((clean["OCC_YEAR"] >= 2025).sum())),
        "clean.years_with_empty_class": _count(
            int(((per_year["sum"] == 0) | (per_year["sum"] == per_year["size"])).sum()),
        ),
        "clean.neighbourhoods": _count(clean["NEIGHBOURHOOD_158"].nunique()),
        "clean.neighbourhoods_over_1000": _count(
            int((clean["NEIGHBOURHOOD_158"].value_counts() >= 1000).sum()),
        ),
        "raw.injury_share": _share1(raw["INJURY_COLLISIONS"].eq("YES").mean() * 100),
        "raw.nr_injury_share": _share1(
            raw.loc[unknown, "INJURY_COLLISIONS"].eq("YES").mean() * 100,
        ),
        "raw.ftr_positive": _share1(raw["FTR_COLLISIONS"].eq("YES").mean() * 100),
        "raw.pd_positive": _share1(raw["PD_COLLISIONS"].eq("YES").mean() * 100),
        "raw.fatalities_rows": _count(int((raw["FATALITIES"] > 0).sum())),
        "raw.fatalities_share": _share((raw["FATALITIES"] > 0).mean() * 100),
        "desc.injury_given_pedestrian": _share1(
            raw.loc[raw["PEDESTRIAN"].eq("YES"), "INJURY_COLLISIONS"].eq("YES").mean() * 100,
        ),
        "desc.injury_given_bicycle": _share1(
            raw.loc[raw["BICYCLE"].eq("YES"), "INJURY_COLLISIONS"].eq("YES").mean() * 100,
        ),
    }


def _model_facts(clean: pd.DataFrame) -> dict[str, str]:
    features = _features(clean)
    train = clean["OCC_YEAR"] <= 2024
    test = clean["OCC_YEAR"] >= 2025

    vru = _fit_score(_logistic(CATEGORICAL), features, _vru(clean), train, test)
    bike = _fit_score(_logistic(CATEGORICAL), features, clean["BICYCLE"].eq("YES"), train, test)
    vru_tree = _fit_score(_tree(CATEGORICAL), features, _vru(clean), train, test)
    bike_tree = _fit_score(_tree(CATEGORICAL), features, clean["BICYCLE"].eq("YES"), train, test)

    rejected = {
        "injury": clean["INJURY_COLLISIONS"].eq("YES"),
        "ftr": clean["FTR_COLLISIONS"].eq("YES"),
        "pd": clean["PD_COLLISIONS"].eq("YES"),
    }
    facts = {
        "model.vru.auc": _dec(vru.auc),
        "model.vru.top_decile": f"{vru.top_decile * 100:.1f}%",
        "model.vru.lift": _ratio(vru.lift),
        "model.bike.auc": _dec(bike.auc),
        "model.bike.top_decile": _share(bike.top_decile * 100),
        "model.bike.lift": _ratio(bike.lift),
        "model.bike.bottom_decile": _share(bike.bottom_decile * 100),
        "model.vru.tree_auc": _dec(vru_tree.auc),
        "model.bike.tree_auc": _dec(bike_tree.auc),
    }
    for name, target in rejected.items():
        score = _fit_score(_logistic(CATEGORICAL), features, target, train, test)
        facts[f"model.{name}.auc"] = _dec(score.auc)
    return facts


def _ablation_facts(clean: pd.DataFrame) -> dict[str, str]:
    features = _features(clean)
    train = clean["OCC_YEAR"] <= 2024
    test = clean["OCC_YEAR"] >= 2025
    target = clean["BICYCLE"].eq("YES")
    combinations = {
        "ablation.hour": ["hour"],
        "ablation.month": ["month"],
        "ablation.hood": ["hood"],
        "ablation.month_hood": ["month", "hood"],
    }
    facts: dict[str, str] = {}
    for key, columns in combinations.items():
        categorical = [column for column in columns if column in CATEGORICAL]
        subset = features.loc[:, columns]
        score = _fit_score(_logistic(categorical), subset, target, train, test)
        facts[key] = _dec(score.auc)
    return facts


def _descriptive_facts(clean: pd.DataFrame) -> dict[str, str]:
    grouped = clean.groupby("NEIGHBOURHOOD_158")
    sizes = grouped.size()
    busy = sizes[sizes >= 1000].index
    bike = grouped.apply(
        lambda hood: hood["BICYCLE"].eq("YES").mean() * 100,
        include_groups=False,
    )
    bike = bike.loc[busy].sort_values(ascending=False)
    by_hour = clean.groupby("OCC_HOUR")["PEDESTRIAN"].apply(
        lambda flag: flag.eq("YES").mean() * 1000,
    )
    return {
        "desc.bike_share_max": _share(float(bike.iloc[0])),
        "desc.bike_share_max_hood": str(bike.index[0]),
        "desc.bike_share_min": _share(float(bike.iloc[-1])),
        "desc.bike_share_min_hood": str(bike.index[-1]),
        "desc.ped_per_1000_at_04": _one_dp(float(by_hour.loc[4])),
        "desc.ped_per_1000_at_21": _one_dp(float(by_hour.loc[21])),
    }


def _report(title: str, measurements: dict[str, str]) -> int:
    print(f"\n{title}")
    failures = 0
    for key, actual in measurements.items():
        expected = CLAIMS.get(key)
        if expected is None:
            raise SystemExit(f"no figure recorded in the ADR for measured key {key!r}")
        if actual == expected:
            print(f"  {key:<36} {actual:>26}  ok")
            continue
        failures += 1
        print(f"  {key:<36} {actual:>26}  FAIL (adr says {expected})")
    return failures


def main() -> None:
    """Re-derive every ADR 0001 figure and exit non-zero if one disagrees with the prose."""
    started = perf_counter()
    auto = _load("Auto_Theft_Open_Data_*.csv*")
    raw = _load("Traffic_Collisions_Open_Data_*.csv*")
    clean = _clean(raw)

    failures = 0
    failures += _report("Auto Theft (rejected)", _auto_theft_facts(auto))
    failures += _report("Traffic Collisions (shape)", _collision_facts(raw))
    failures += _report("Cleaning and split", _cleaning_facts(raw, clean))
    failures += _report("Models", _model_facts(clean))
    failures += _report("Feature ablation (BICYCLE)", _ablation_facts(clean))
    failures += _report("Descriptives", _descriptive_facts(clean))

    total = len(CLAIMS)
    elapsed = perf_counter() - started
    print(f"\n{total - failures}/{total} figures match the ADR ({elapsed:.1f}s)")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
