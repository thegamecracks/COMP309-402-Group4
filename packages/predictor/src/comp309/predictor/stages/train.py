"""Stage 5 — fit and serialize the ADR 0008 model matrix using the locked training split.

The matrix is fitted here and each candidate's served decision threshold is selected here
too, from out-of-fold predictions on the same rows (ADR 0010), so no cutoff is ever chosen
against the locked test partition. Stage 6 publishes both.
"""

import logging
import pickle
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Final, cast

import imblearn
import numpy as np
import pandas as pd
import sklearn
from comp309.predictor.artifacts import (
    METRICS_FILE,
    MODELS_DIR,
    PROCESSED_DIR,
    TRAIN_FILE,
    staging_dir,
)
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.evaluation import FloatArray
from comp309.predictor.execution import BLAS_THREADS, N_JOBS, pinned
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.lock import RANDOM_STATE, verify
from comp309.predictor.metrics import (
    RESAMPLED_TIERS,
    Algorithm,
    CandidateRecord,
    CvScores,
    Encoding,
    Execution,
    JsonValue,
    Metrics,
    Tier,
    Validation,
    candidate_id,
)
from comp309.predictor.model import CategoryValue, FittedPipeline, ModelBundle, Node
from comp309.predictor.snap import choose_threshold, measure_counts
from comp309.predictor.threshold import Choice, f1_at, select_threshold
from comp309.predictor.transformers import MONTHS, WEEKDAYS, CollisionCleaner, CyclicTimeEncoder
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImblearnPipeline
from joblib import Memory, Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

__all__ = ("CANDIDATES", "Candidate", "run")

log = logging.getLogger(__name__)

CV_FOLDS: Final = 3
SEARCH_ITERATIONS: Final = 3
SAMPLER_NEIGHBORS: Final = 5
REFIT_METRIC: Final = "average_precision"
LABELS: Final = (LABEL, SECONDARY_LABEL)
TIERS: Final = ("smote", "adasyn", "weighted", "none")
"""ADR 0008's balance axis, strongest intervention first."""
TIME_COLUMNS: Final = FEATURE_COLUMNS[:3]
COORDINATE_COLUMNS: Final = FEATURE_COLUMNS[3:]
SCORING: Final = {
    REFIT_METRIC: "average_precision",
    "roc_auc": "roc_auc",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": make_scorer(f1_score, zero_division=0),
}


@dataclass(frozen=True)
class Candidate:
    """One factor combination, or one encoding in the ablation pair."""

    label: str
    algorithm: Algorithm
    tier: Tier
    encoding: Encoding = "cyclic"

    @property
    def resampled(self) -> bool:
        """Whether the candidate balances its classes with a sampler."""
        return self.tier in RESAMPLED_TIERS

    @property
    def id(self) -> str:
        """A stable id used for the pickle and its metrics entry."""
        return candidate_id(
            self.label,
            self.algorithm,
            self.tier,
            encoding=self.encoding,
        )


CANDIDATES: Final = (
    *(
        Candidate(label, algorithm, tier)
        for label, algorithm, tier in product(
            LABELS,
            ("logistic_regression", "decision_tree"),
            TIERS,
        )
    ),
    # The one-hot half of the encoding ablation; its cyclic partner is the `none` cell.
    Candidate(LABEL, "logistic_regression", "none", encoding="onehot"),
)


@dataclass(frozen=True)
class Tuned:
    """One fitted candidate and the out-of-fold evidence behind its cutoff."""

    record: CandidateRecord
    """The entry `metrics.json` publishes, threshold included."""
    out_of_fold_f1: float
    """The F1 the cutoff scored on the rows it was selected from."""
    flagged_rate: float
    """The share of training rows the cutoff calls positive."""
    fold_f1: tuple[float, ...]
    """Each fold's F1 at the selected cutoff, so a cutoff resting on one fold shows."""


def run(*, processed_dir: Path = PROCESSED_DIR, models_dir: Path = MODELS_DIR) -> None:
    """Read the training split, fit the matrix, and publish their artifacts."""
    started = perf_counter()
    locked = verify(TRAIN_FILE, processed_dir)
    source, train_sha256 = locked.path, locked.sha256
    log.info("train: reading %s, sha256 %s (matches the lock)", source, train_sha256[:12])
    columns = [*FEATURE_COLUMNS, *LABELS]
    train = pd.read_csv(source, usecols=columns)
    features = train.loc[:, list(FEATURE_COLUMNS)]
    categories: dict[str, tuple[CategoryValue, ...]] = {
        name: tuple(sorted(features[name].dropna().unique().tolist())) for name in TIME_COLUMNS
    }
    bounds = {
        name: (float(features[name].min()), float(features[name].max()))
        for name in COORDINATE_COLUMNS
    }
    hours, weekdays, months = (len(categories[name]) for name in TIME_COLUMNS)
    (lat_low, lat_high), (lon_low, lon_high) = (bounds[name] for name in COORDINATE_COLUMNS)
    log.debug(
        "train: %s hours, %s weekdays, %s months; latitude %.4f..%.4f, longitude %.4f..%.4f",
        hours,
        weekdays,
        months,
        lat_low,
        lat_high,
        lon_low,
        lon_high,
    )
    nodes, minimum_node_collisions = _training_nodes(features)
    log.info(
        "train: %s snap nodes, %s+ collisions each",
        f"{len(nodes):,}",
        f"{minimum_node_collisions:,}",
    )

    with staging_dir(models_dir) as output, pinned():
        # A fold's preprocessing can be reused by each search trial and by the candidates
        # that differ only in their tier.
        memory = Memory(output / "cache", verbose=0)
        log.debug(
            "train: %s workers, %s BLAS thread each; caching fitted steps in %s",
            N_JOBS,
            BLAS_THREADS,
            memory.location,
        )
        order = _dispatch_order()
        log.info(
            "train: fitting %s candidates on %s workers: %s",
            len(order),
            N_JOBS,
            ", ".join(candidate.id for candidate in order),
        )
        # Streamed rather than collected: the fits take minutes, and a candidate's score
        # is worth reading before the next one finishes. Only the parent logs, because a
        # worker process cannot carry this process's handler.
        by_id: dict[str, CandidateRecord] = {}
        for tuned in Parallel(n_jobs=N_JOBS, batch_size=1, return_as="generator_unordered")(
            delayed(_fit_bundle)(
                candidate,
                features,
                train[candidate.label],
                memory,
                output,
                categories,
                bounds,
                nodes,
            )
            for candidate in order
        ):
            record = tuned.record
            log.info(
                "train: finished %s (average precision %.3f, f1 %.3f); serves at %.3f",
                record.id,
                record.cv_scores.average_precision,
                record.cv_scores.f1,
                record.threshold,
            )
            log.debug(
                "train:   %s flags %.1f%% of the training rows; out-of-fold f1 %.3f, by fold %s",
                record.id,
                100 * tuned.flagged_rate,
                tuned.out_of_fold_f1,
                ", ".join(f"{score:.3f}" for score in tuned.fold_f1),
            )
            by_id[record.id] = record
        records = [by_id[candidate.id] for candidate in CANDIDATES]

        metrics = Metrics(
            train_rows=len(train),
            train_sha256=train_sha256,
            random_state=RANDOM_STATE,
            versions={
                "scikit_learn": sklearn.__version__,
                "imbalanced_learn": imblearn.__version__,
            },
            execution=Execution(n_jobs=N_JOBS, blas_threads=BLAS_THREADS),
            minimum_node_collisions=minimum_node_collisions,
            validation=Validation(folds=CV_FOLDS, refit_metric=REFIT_METRIC),
            candidates=tuple(records),
        )
        (output / METRICS_FILE).write_text(
            metrics.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        for candidate in CANDIDATES:
            filename = f"{candidate.id}.pkl"
            (output / filename).replace(models_dir / filename)
            log.debug("train: published %s", models_dir / filename)
        (output / METRICS_FILE).replace(models_dir / METRICS_FILE)
        log.debug("train: published %s", models_dir / METRICS_FILE)
    log.info(
        "train: fitted %s candidates in %.1fs; bundles and %s under %s/",
        len(records),
        perf_counter() - started,
        METRICS_FILE,
        models_dir,
    )


def _dispatch_order() -> tuple[Candidate, ...]:
    """Order the fits longest-first, so one slow candidate cannot set the whole run's clock.

    ``records`` is rebuilt in ``CANDIDATES`` order afterwards, so the published
    ``metrics.json`` does not inherit the scheduler's ordering.
    """
    algorithm_cost = {"decision_tree": 0, "logistic_regression": 1}
    return tuple(
        sorted(
            CANDIDATES,
            key=lambda candidate: (algorithm_cost[candidate.algorithm], not candidate.resampled),
        ),
    )


def _fit_bundle(
    candidate: Candidate,
    features: pd.DataFrame,
    target: pd.Series,
    memory: Memory,
    output: Path,
    categories: dict[str, tuple[CategoryValue, ...]],
    bounds: dict[str, tuple[float, float]],
    nodes: tuple[Node, ...],
) -> Tuned:
    """Fit one candidate, pickle its bundle into ``output``, and return its record."""
    pipeline, tuned = _fit(candidate, features, target, memory)
    bundle = ModelBundle(pipeline, FEATURE_COLUMNS, categories, bounds, nodes)
    with (output / f"{candidate.id}.pkl").open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return tuned


def _sampling(pipeline: FittedPipeline) -> dict[str, JsonValue] | None:
    """Read the fitted balance step instead of restating its settings."""
    sampler = pipeline.named_steps["balance"]
    if sampler == "passthrough":
        return None
    neighbors = sampler.k_neighbors if isinstance(sampler, SMOTE) else sampler.n_neighbors
    return {
        "strategy": sampler.sampling_strategy,
        "neighbors": int(neighbors.n_neighbors) - 1,
    }


def _training_nodes(features: pd.DataFrame) -> tuple[tuple[Node, ...], int]:
    counts = cast(
        "pd.Series",
        features.groupby(list(COORDINATE_COLUMNS), sort=True).size(),
    )
    spacing, measurements = measure_counts(counts)
    threshold = choose_threshold(spacing, measurements).minimum_count
    nodes = tuple((float(lat), float(lon)) for lat, lon in counts[counts >= threshold].index)
    return nodes, threshold


def _encode(candidate: Candidate) -> ColumnTransformer:
    if candidate.encoding == "cyclic":
        ordinal = OrdinalEncoder(categories=[list(range(24)), list(WEEKDAYS), list(MONTHS)])
        time_steps = [("ordinal", ordinal), ("cyclic", CyclicTimeEncoder())]
    else:
        time_steps = [("onehot", OneHotEncoder(handle_unknown="ignore"))]
    time = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), *time_steps])
    coordinates = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "scale",
                StandardScaler() if candidate.algorithm == "logistic_regression" else "passthrough",
            ),
        ],
    )
    return ColumnTransformer(
        [
            ("time", time, list(TIME_COLUMNS)),
            ("coordinates", coordinates, list(COORDINATE_COLUMNS)),
        ],
    )


def _fit(
    candidate: Candidate,
    features: pd.DataFrame,
    target: pd.Series,
    memory: Memory,
) -> tuple[FittedPipeline, Tuned]:
    class_weight = "balanced" if candidate.tier == "weighted" else None
    if candidate.algorithm == "logistic_regression":
        estimator = LogisticRegression(
            class_weight=class_weight,
            max_iter=300,
            random_state=RANDOM_STATE,
        )
        params = {"model__C": [0.1, 1.0, 10.0]}
    else:
        estimator = DecisionTreeClassifier(class_weight=class_weight, random_state=RANDOM_STATE)
        params = {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [50, 100, 200]}
    # Imbalanced-learn excludes the query row itself from the neighbor estimator's results.
    neighbors = NearestNeighbors(n_neighbors=SAMPLER_NEIGHBORS + 1, algorithm="kd_tree")
    if candidate.tier == "smote":
        balance = SMOTE(k_neighbors=neighbors, random_state=RANDOM_STATE)
    elif candidate.tier == "adasyn":
        balance = ADASYN(n_neighbors=neighbors, random_state=RANDOM_STATE)
    else:
        balance = "passthrough"
    steps = [
        ("clean", CollisionCleaner()),
        ("encode", _encode(candidate)),
        ("balance", balance),
        ("model", estimator),
    ]
    pipeline = (
        ImblearnPipeline(steps, memory=memory)
        if candidate.resampled
        else Pipeline(steps, memory=memory)
    )
    # One splitter for the search and for the out-of-fold threshold pass, so the cutoff is
    # selected on exactly the folds the scores beside it were validated on.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        pipeline,
        params,
        n_iter=SEARCH_ITERATIONS,
        scoring=SCORING,
        refit=REFIT_METRIC,
        cv=cv,
        random_state=RANDOM_STATE,
        error_score="raise",
    )
    search.fit(features, target)
    fitted = search.best_estimator_
    fitted.memory = None
    choice, probabilities = _out_of_fold(fitted, features, target, memory, cv)
    tuned = Tuned(
        record=CandidateRecord(
            id=candidate.id,
            artifact=f"{candidate.id}.pkl",
            label=candidate.label,
            algorithm=candidate.algorithm,
            tier=candidate.tier,
            class_weight=class_weight,
            encoding=candidate.encoding,
            random_state=RANDOM_STATE,
            search_space=params,
            search_iterations=search.n_iter,
            parameters=fitted.named_steps["model"].get_params(deep=False),
            sampling=_sampling(fitted),
            cv_scores=CvScores(
                **{
                    metric: float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
                    for metric in SCORING
                },
            ),
            threshold=choice.threshold,
            threshold_objective="f1",
            threshold_folds=CV_FOLDS,
        ),
        out_of_fold_f1=choice.f1,
        flagged_rate=choice.flagged_rate,
        fold_f1=_fold_f1(cv, features, target, probabilities, choice.threshold),
    )
    return fitted, tuned


def _out_of_fold(
    fitted: FittedPipeline,
    features: pd.DataFrame,
    target: pd.Series,
    memory: Memory,
    cv: StratifiedKFold,
) -> tuple[Choice, FloatArray]:
    """Score every training row from a fold that did not fit on it, then pick the cutoff.

    The pass refits the selected parameters on the search's own folds, so a row's
    probability comes from a model that never saw that row (ADR 0010). The encoder and
    sampler fits are shared with the search through the pipeline's cache, so only the
    estimators are fitted a second time.
    """
    scoring = clone(fitted)
    scoring.memory = memory
    predicted = cross_val_predict(scoring, features, target, cv=cv, method="predict_proba")
    positive = np.flatnonzero(np.asarray(fitted.classes_) == 1)
    if positive.size != 1:
        raise ValueError(f"the fitted pipeline has {positive.size} positive classes, not 1")
    probabilities = np.asarray(predicted[:, int(positive[0])], dtype=np.float64)
    return select_threshold(target.to_numpy(dtype=bool), probabilities), probabilities


def _fold_f1(
    cv: StratifiedKFold,
    features: pd.DataFrame,
    target: pd.Series,
    probabilities: FloatArray,
    threshold: float,
) -> tuple[float, ...]:
    """Return each fold's F1 at the selected cutoff, so a cutoff resting on one fold shows."""
    observed = target.to_numpy(dtype=bool)
    return tuple(
        f1_at(observed[test], probabilities[test], threshold)
        for _, test in cv.split(features, target)
    )
