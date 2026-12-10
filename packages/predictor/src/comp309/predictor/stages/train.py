"""Stage 5 — fit and serialize the ADR 0004 model matrix using the locked training split."""

import json
import logging
import os
import pickle
from dataclasses import dataclass
from hashlib import file_digest
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Final, cast

import imblearn
import pandas as pd
import sklearn
from comp309.predictor.artifacts import PROCESSED_DIR, staging_dir
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.model import CategoryValue, FittedPipeline, ModelBundle, Node
from comp309.predictor.snap import choose_threshold, measure_counts
from comp309.predictor.stages.features import FEATURE_COLUMNS
from comp309.predictor.stages.split import RANDOM_STATE, SPLIT_STATS_FILE, TRAIN_FILE, SplitStats
from comp309.predictor.transformers import MONTHS, WEEKDAYS, CollisionCleaner, CyclicTimeEncoder
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImblearnPipeline
from joblib import Memory, Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

log = logging.getLogger(__name__)

MODELS_DIR: Final = Path("models")
METRICS_FILE: Final = "metrics.json"
CV_FOLDS: Final = 3
SEARCH_ITERATIONS: Final = 3
N_JOBS: Final = max(1, min(8, os.process_cpu_count() or 1))
"""Candidates fitted at once, capped so a wide host is not oversubscribed."""

BLAS_THREADS: Final = 1
"""Linear algebra threads per fit, in this process and in every worker it spawns."""

THREAD_ENVIRONMENT: Final = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
"""Variables a worker process reads when it imports numpy, one thread pool per backend."""
SAMPLER_NEIGHBORS: Final = 5
REFIT_METRIC: Final = "average_precision"
LABELS: Final = (LABEL, SECONDARY_LABEL)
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
    """One factor combination, or one encoding in the report-only control pair."""

    label: str
    algorithm: str
    balance: str
    weighted: bool
    encoding: str = "cyclic"

    @property
    def served(self) -> bool:
        """Whether the candidate belongs to the served model matrix."""
        return self.balance != "passthrough"

    @property
    def id(self) -> str:
        """A stable id used for the pickle and its metrics entry."""
        if not self.served:
            return f"{self.label.lower()}-{self.algorithm}-control-{self.encoding}"
        weights = "balanced" if self.weighted else "unweighted"
        return f"{self.label.lower()}-{self.algorithm}-{self.balance}-{weights}"


CANDIDATES: Final = (
    *(
        Candidate(label, algorithm, sampler, weighted)
        for label, algorithm, sampler, weighted in product(
            LABELS,
            ("logistic_regression", "decision_tree"),
            ("smote", "adasyn"),
            (False, True),
        )
    ),
    Candidate(LABEL, "logistic_regression", "passthrough", weighted=False, encoding="onehot"),
    Candidate(LABEL, "logistic_regression", "passthrough", weighted=False),
)


def run() -> None:
    """Read the training split, fit the matrix and controls, and publish their artifacts."""
    started = perf_counter()
    source = PROCESSED_DIR / TRAIN_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor split` first.")
    train_sha256 = _locked_train_digest(source)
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

    with staging_dir(MODELS_DIR) as output, threadpool_limits(limits=BLAS_THREADS):
        _limit_workers()
        # The same fold's preprocessing and resampling can be reused by each search trial
        # and by the matching weighted/unweighted candidate.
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
        by_id: dict[str, dict[str, object]] = {}
        for record in Parallel(n_jobs=N_JOBS, batch_size=1, return_as="generator_unordered")(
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
            scores = cast("dict[str, float]", record["cv_scores"])
            log.info(
                "train: finished %s (average precision %.3f, f1 %.3f)",
                record["id"],
                scores[REFIT_METRIC],
                scores["f1"],
            )
            by_id[str(record["id"])] = record
        records = [by_id[candidate.id] for candidate in CANDIDATES]

        metrics = {
            "train_rows": len(train),
            "train_sha256": train_sha256,
            "random_state": RANDOM_STATE,
            "versions": {
                "scikit_learn": sklearn.__version__,
                "imbalanced_learn": imblearn.__version__,
            },
            "execution": {"n_jobs": N_JOBS, "blas_threads": BLAS_THREADS},
            "minimum_node_collisions": minimum_node_collisions,
            "validation": {"folds": CV_FOLDS, "refit_metric": REFIT_METRIC},
            "candidates": records,
        }
        (output / METRICS_FILE).write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for candidate in CANDIDATES:
            filename = f"{candidate.id}.pkl"
            (output / filename).replace(MODELS_DIR / filename)
            log.debug("train: published %s", MODELS_DIR / filename)
        (output / METRICS_FILE).replace(MODELS_DIR / METRICS_FILE)
        log.debug("train: published %s", MODELS_DIR / METRICS_FILE)
    log.info(
        "train: fitted %s candidates in %.1fs; bundles and %s under %s/",
        len(records),
        perf_counter() - started,
        METRICS_FILE,
        MODELS_DIR,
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
            key=lambda candidate: (algorithm_cost[candidate.algorithm], not candidate.served),
        ),
    )


def _limit_workers() -> None:
    """Pin the thread pools of the processes ``Parallel`` spawns.

    ``threadpool_limits`` above governs this process, but it cannot reach a worker
    that imports numpy after being spawned, so each worker reads its limit from the
    environment instead. Without this every worker opens a full-width pool of its
    own and the run spends its time in contention rather than in the fits.
    """
    for variable in THREAD_ENVIRONMENT:
        os.environ[variable] = str(BLAS_THREADS)


def _fit_bundle(
    candidate: Candidate,
    features: pd.DataFrame,
    target: pd.Series,
    memory: Memory,
    output: Path,
    categories: dict[str, tuple[CategoryValue, ...]],
    bounds: dict[str, tuple[float, float]],
    nodes: tuple[Node, ...],
) -> dict[str, object]:
    """Fit one candidate, pickle its bundle into ``output``, and return its metrics record."""
    pipeline, record = _fit(candidate, features, target, memory)
    bundle = ModelBundle(pipeline, FEATURE_COLUMNS, categories, bounds, nodes)
    with (output / f"{candidate.id}.pkl").open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return record


def _locked_train_digest(source: Path) -> str:
    """Verify the training file against stage 4's lock and return the locked digest."""
    lock = PROCESSED_DIR / SPLIT_STATS_FILE
    if not lock.is_file():
        raise FileNotFoundError(f"{lock} is missing. Run `uv run comp309-predictor split` first.")
    stats = SplitStats.model_validate_json(lock.read_text(encoding="utf-8"))
    with source.open("rb") as artifact:
        digest = file_digest(artifact, "sha256").hexdigest()
    locked = stats.sha256[TRAIN_FILE]
    if digest != locked:
        raise RuntimeError(
            f"{source} does not match the digest locked in {lock}. "
            "Delete it and rerun `uv run comp309-predictor split`.",
        )
    return locked


def _sampling(pipeline: FittedPipeline) -> dict[str, object] | None:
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
) -> tuple[FittedPipeline, dict[str, object]]:
    class_weight = "balanced" if candidate.weighted else None
    if candidate.algorithm == "logistic_regression":
        estimator = LogisticRegression(
            class_weight=class_weight,
            max_iter=300,
            random_state=RANDOM_STATE,
        )
        params = {"model__C": [0.1, 1.0, 10.0] if candidate.served else [1.0]}
    else:
        estimator = DecisionTreeClassifier(class_weight=class_weight, random_state=RANDOM_STATE)
        params = {"model__max_depth": [6, 10, 14], "model__min_samples_leaf": [50, 100, 200]}
    # Imbalanced-learn excludes the query row itself from the neighbor estimator's results.
    neighbors = NearestNeighbors(n_neighbors=SAMPLER_NEIGHBORS + 1, algorithm="kd_tree")
    if candidate.balance == "smote":
        balance = SMOTE(k_neighbors=neighbors, random_state=RANDOM_STATE)
    elif candidate.balance == "adasyn":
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
        if candidate.served
        else Pipeline(steps, memory=memory)
    )
    search = RandomizedSearchCV(
        pipeline,
        params,
        n_iter=SEARCH_ITERATIONS if candidate.served else 1,
        scoring=SCORING,
        refit=REFIT_METRIC,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        error_score="raise",
    )
    search.fit(features, target)
    fitted = search.best_estimator_
    fitted.memory = None
    return fitted, {
        "id": candidate.id,
        "artifact": f"{candidate.id}.pkl",
        "served": candidate.served,
        "label": candidate.label,
        "algorithm": candidate.algorithm,
        "balance": candidate.balance,
        "class_weight": class_weight,
        "encoding": candidate.encoding,
        "random_state": RANDOM_STATE,
        "search_space": params,
        "search_iterations": search.n_iter,
        "parameters": fitted.named_steps["model"].get_params(deep=False),
        "sampling": _sampling(fitted),
        "cv_scores": {
            metric: float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
            for metric in SCORING
        },
    }
