"""Stage 6 — score every bundle on the locked test partition and publish the comparison."""

import json
import logging
import os
import pickle
import shutil
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from typing import Final, Literal, cast

import imblearn
import numpy as np
import pandas as pd
import sklearn
from comp309.predictor.artifacts import PROCESSED_DIR, staging_dir
from comp309.predictor.evaluation import (
    COMPARISON_FILE,
    EVALUATION_FILE,
    MANIFEST_FILE,
    Algorithm,
    Balance,
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Degeneracy,
    Encoding,
    Evaluation,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
    RocCurve,
    bootstrap_scores,
    confusion_at,
    degeneracy,
    importances,
    interval,
    positive_probabilities,
    ranking_scores,
    render_comparison,
    render_confusion,
    render_roc,
    roc_curve,
    threshold_scores,
)
from comp309.predictor.label import LABEL, SECONDARY_LABEL
from comp309.predictor.model import ModelBundle
from comp309.predictor.stages.features import FEATURE_COLUMNS
from comp309.predictor.stages.split import (
    RANDOM_STATE,
    SPLIT_STATS_FILE,
    TEST_FILE,
    TRAIN_FILE,
    SplitStats,
)
from comp309.predictor.stages.train import (
    BLAS_THREADS,
    METRICS_FILE,
    MODELS_DIR,
    N_JOBS,
    THREAD_ENVIRONMENT,
)
from joblib import Parallel, delayed

log = logging.getLogger(__name__)

FIGURES_DIR: Final = Path("figures")
EVALUATE_DIR: Final = "evaluate"
"""Stage 6's figures live in their own directory, replaced as a whole on every run."""

BOOTSTRAP_DRAWS: Final = 1000
"""Resamples per candidate; enough for a 95% interval to resolve the candidates that matter."""

LABELS: Final = (LABEL, SECONDARY_LABEL)
POSITIVE_NAMES: Final = {LABEL: "VRU", SECONDARY_LABEL: "BICYCLE"}
"""The class names `docs/build/api.md` returns in a decision."""


def run() -> None:
    """Read the locked test partition, score every bundle, and publish the report."""
    started = perf_counter()
    stats, test_sha256 = _locked_test()
    source = PROCESSED_DIR / TEST_FILE
    metrics = _read_metrics(stats)

    records = cast("list[dict[str, object]]", metrics["candidates"])
    ids = [str(record["id"]) for record in records]
    bundles = _load_bundles(ids)

    columns = [*FEATURE_COLUMNS, *LABELS]
    test = pd.read_csv(source, usecols=columns)
    targets = {label: test[label].to_numpy(dtype=bool) for label in LABELS}
    log.info(
        "evaluate: reading %s, sha256 %s (matches the lock), %s rows, %s",
        source,
        test_sha256[:12],
        f"{len(test):,}",
        ", ".join(f"{int(target.sum()):,} {label} positives" for label, target in targets.items()),
    )
    locked = LockedTest(
        rows=len(test),
        sha256=test_sha256,
        labels={
            label: LabelSummary(positives=int(target.sum()), rate=float(target.mean()))
            for label, target in targets.items()
        },
    )

    controls = sum(1 for record in records if record["balance"] == "passthrough")
    log.info(
        "evaluate: scoring %s bundles (%s candidates + %s controls)",
        len(records),
        len(records) - controls,
        controls,
    )
    validation = {
        str(record["id"]): float(cast("dict[str, float]", record["cv_scores"])["average_precision"])
        for record in records
    }
    probabilities, measured = _score_all(records, bundles, test, targets)

    started_bootstrap = perf_counter()
    log.info(
        "evaluate: drawing %s paired bootstrap resamples per label with seed %s on %s workers",
        f"{BOOTSTRAP_DRAWS:,}",
        RANDOM_STATE,
        N_JOBS,
    )
    draws = _bootstrap_all(ids, records, probabilities, targets)
    verdicts = _verdicts(probabilities, draws, records)
    log.info(
        "evaluate: bootstrap finished in %.1fs; %s pairs indistinguishable",
        perf_counter() - started_bootstrap,
        sum(1 for verdict in verdicts.values() if verdict.near_duplicate_of) // 2,
    )

    candidates = tuple(
        _candidate(record, measured, draws, verdicts, bundles, validation) for record in records
    )
    evaluation = Evaluation(
        test=locked,
        random_state=RANDOM_STATE,
        bootstrap=Bootstrap(draws=BOOTSTRAP_DRAWS, seed=RANDOM_STATE, stratified=True),
        versions={
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": imblearn.__version__,
        },
        candidates=candidates,
    )
    manifest = _manifest(evaluation, records)

    started_figures = perf_counter()
    with staging_dir(FIGURES_DIR) as staging:
        target = staging / EVALUATE_DIR
        target.mkdir()
        count = _write_figures(target, candidates, probabilities, targets)
        published = FIGURES_DIR / EVALUATE_DIR
        if published.exists():
            shutil.rmtree(published)
        target.replace(published)
    log.info(
        "evaluate: wrote %s figures under %s/ (%.1fs)",
        count,
        published,
        perf_counter() - started_figures,
    )

    with staging_dir(MODELS_DIR) as output:
        (output / EVALUATION_FILE).write_text(
            evaluation.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (output / MANIFEST_FILE).write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        (output / COMPARISON_FILE).write_text(
            render_comparison(evaluation, validation),
            encoding="utf-8",
        )
        for filename in (EVALUATION_FILE, MANIFEST_FILE, COMPARISON_FILE):
            (output / filename).replace(MODELS_DIR / filename)
            log.debug("evaluate: published %s", MODELS_DIR / filename)
    log.info(
        "evaluate: published %s, %s, and %s under %s/",
        COMPARISON_FILE,
        MANIFEST_FILE,
        EVALUATION_FILE,
        MODELS_DIR,
    )
    log.info(
        "evaluate: evaluated %s candidates in %.1fs",
        len(candidates),
        perf_counter() - started,
    )


def _locked_test() -> tuple[SplitStats, str]:
    """Verify the test file against stage 4's lock and return the lock and its digest."""
    source = PROCESSED_DIR / TEST_FILE
    if not source.is_file():
        raise FileNotFoundError(f"{source} is missing. Run `uv run comp309-predictor split` first.")
    lock = PROCESSED_DIR / SPLIT_STATS_FILE
    if not lock.is_file():
        raise FileNotFoundError(f"{lock} is missing. Run `uv run comp309-predictor split` first.")
    stats = SplitStats.model_validate_json(lock.read_text(encoding="utf-8"))
    with source.open("rb") as artifact:
        digest = file_digest(artifact, "sha256").hexdigest()
    if digest != stats.sha256[TEST_FILE]:
        raise RuntimeError(
            f"{source} does not match the digest locked in {lock}. "
            "Delete it and rerun `uv run comp309-predictor split`.",
        )
    return stats, digest


def _read_metrics(stats: SplitStats) -> dict[str, object]:
    """Read stage 5's metrics and check they describe the training split stage 4 locked."""
    path = MODELS_DIR / METRICS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `uv run comp309-predictor train` first.")
    metrics = cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))
    if metrics.get("train_sha256") != stats.sha256[TRAIN_FILE]:
        raise RuntimeError(
            f"{path} was measured on a different {TRAIN_FILE} than the lock names. "
            "Run `uv run comp309-predictor train` again.",
        )
    return metrics


def _load_bundles(ids: list[str]) -> dict[str, ModelBundle]:
    """Load one bundle per published candidate, and refuse a directory that disagrees."""
    present = {path.stem for path in MODELS_DIR.glob("*.pkl")}
    missing = sorted(set(ids) - present)
    unexpected = sorted(present - set(ids))
    if missing:
        raise RuntimeError(
            f"{MODELS_DIR}/ is missing {', '.join(missing)}. "
            "Run `uv run comp309-predictor train` to fit the matrix.",
        )
    if unexpected:
        raise RuntimeError(
            f"{MODELS_DIR}/ holds {', '.join(unexpected)}, which {METRICS_FILE} does not name. "
            "Run `uv run comp309-predictor train` to replace the directory's contents.",
        )

    bundles: dict[str, ModelBundle] = {}
    for candidate_id in ids:
        with (MODELS_DIR / f"{candidate_id}.pkl").open("rb") as handle:
            bundle = cast("ModelBundle", pickle.load(handle))  # noqa: S301 - our own artifact
        if bundle.features != FEATURE_COLUMNS:
            raise RuntimeError(
                f"{candidate_id}.pkl was fitted on {bundle.features}, but stage 3 writes "
                f"{FEATURE_COLUMNS}. Run `uv run comp309-predictor train` again.",
            )
        bundles[candidate_id] = bundle
    log.debug(
        "evaluate: loaded %s bundles, each fitted on %s inputs",
        len(bundles),
        len(FEATURE_COLUMNS),
    )
    return bundles


def _score_all(
    records: list[dict[str, object]],
    bundles: dict[str, ModelBundle],
    test: pd.DataFrame,
    targets: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, tuple[ModelMetrics, Confusion]]]:
    """Score every bundle on the locked rows and log each candidate as it finishes."""
    probabilities: dict[str, np.ndarray] = {}
    measured: dict[str, tuple[ModelMetrics, Confusion]] = {}
    features = test[list(FEATURE_COLUMNS)]
    for record in records:
        candidate_id = str(record["id"])
        target = targets[str(record["label"])]
        scored = positive_probabilities(bundles[candidate_id].pipeline, features)
        probabilities[candidate_id] = scored

        precision, recall, f1 = threshold_scores(target, scored)
        average_precision, roc_auc = ranking_scores(target, scored)
        confusion = confusion_at(target, scored)
        # The interval needs the bootstrap, so the point estimate stands in until it runs.
        measured[candidate_id] = (
            ModelMetrics(
                precision=precision,
                recall=recall,
                f1=f1,
                average_precision=average_precision,
                average_precision_ci=Interval(low=average_precision, high=average_precision),
                roc_auc=roc_auc,
            ),
            confusion,
        )
        log.info(
            "evaluate: scored %s (AP %.4f, ROC AUC %.4f, F1 %.4f)",
            candidate_id,
            average_precision,
            roc_auc,
            f1,
        )
        log.debug(
            "evaluate:   tp=%s fp=%s tn=%s fn=%s",
            confusion.true_positive,
            confusion.false_positive,
            confusion.true_negative,
            confusion.false_negative,
        )
    return probabilities, measured


def _bootstrap_all(
    ids: list[str],
    records: list[dict[str, object]],
    probabilities: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Draw every candidate's bootstrap distribution, one worker per candidate."""
    _limit_workers()
    return dict(
        Parallel(n_jobs=N_JOBS, batch_size=1, return_as="generator_unordered")(
            delayed(_bootstrap)(
                candidate_id,
                targets[str(record["label"])],
                probabilities[candidate_id],
            )
            for candidate_id, record in zip(ids, records, strict=True)
        ),
    )


def _bootstrap(
    candidate_id: str,
    target: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[str, np.ndarray]:
    """Resample one candidate's average precision, on the draws every candidate shares."""
    return candidate_id, bootstrap_scores(
        target,
        probabilities,
        draws=BOOTSTRAP_DRAWS,
        seed=RANDOM_STATE,
        stratified=True,
    )


def _verdicts(
    probabilities: dict[str, np.ndarray],
    draws: dict[str, np.ndarray],
    records: list[dict[str, object]],
) -> dict[str, Degeneracy]:
    """Flag degenerate pairs within each label, where the scores are comparable."""
    verdicts: dict[str, Degeneracy] = {}
    for label in LABELS:
        group = [str(record["id"]) for record in records if record["label"] == label]
        verdicts.update(
            degeneracy(
                {candidate_id: probabilities[candidate_id] for candidate_id in group},
                {candidate_id: draws[candidate_id] for candidate_id in group},
            ),
        )
        for candidate_id in group:
            verdict = verdicts[candidate_id]
            log.debug(
                "evaluate:   %s duplicate_of=%s near=%s max|dp|=%.2e",
                candidate_id,
                verdict.duplicate_of,
                verdict.near_duplicate_of,
                verdict.max_probability_delta,
            )
    return verdicts


def _candidate(
    record: dict[str, object],
    measured: dict[str, tuple[ModelMetrics, Confusion]],
    draws: dict[str, np.ndarray],
    verdicts: dict[str, Degeneracy],
    bundles: dict[str, ModelBundle],
    validation: dict[str, float],
) -> CandidateEvaluation:
    """Assemble one candidate's measurement from the scored row and its bootstrap draws."""
    candidate_id = str(record["id"])
    scores, confusion = measured[candidate_id]
    verdict = verdicts[candidate_id]
    by_input, by_column = importances(bundles[candidate_id].pipeline, list(FEATURE_COLUMNS))
    return CandidateEvaluation(
        id=candidate_id,
        label=str(record["label"]),
        control=record["balance"] == "passthrough",
        metrics=scores.model_copy(update={"average_precision_ci": interval(draws[candidate_id])}),
        confusion=confusion,
        cv_average_precision=validation[candidate_id],
        duplicate_of=verdict.duplicate_of,
        near_duplicate_of=verdict.near_duplicate_of,
        max_probability_delta=verdict.max_probability_delta,
        importance=by_input,
        importance_by_column=by_column,
    )


def _manifest(evaluation: Evaluation, records: list[dict[str, object]]) -> Manifest:
    """Derive the served registry from the evaluation, ranked within each label."""
    metrics = {candidate.id: candidate.metrics for candidate in evaluation.candidates}
    models: list[ManifestModel] = []
    for label in LABELS:
        group = sorted(
            (record for record in records if record["label"] == label),
            key=lambda record: -metrics[str(record["id"])].average_precision,
        )
        models.extend(
            ManifestModel(
                id=str(record["id"]),
                label=str(record["label"]),
                algorithm=cast("Algorithm", record["algorithm"]),
                balance=cast("Balance", record["balance"]),
                class_weight=cast("Literal['balanced'] | None", record["class_weight"]),
                encoding=cast("Encoding", record["encoding"]),
                control=record["balance"] == "passthrough",
                metrics=metrics[str(record["id"])],
            )
            for record in group
        )
    return Manifest(test=evaluation.test, models=tuple(models))


def _write_figures(
    out_dir: Path,
    candidates: tuple[CandidateEvaluation, ...],
    probabilities: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> int:
    """Draw each candidate's confusion matrix and ROC, plus the per-label overlays."""
    curves: dict[str, RocCurve] = {}
    for candidate in candidates:
        target = targets[candidate.label]
        false_positive, true_positive = roc_curve(target, probabilities[candidate.id])
        curves[candidate.id] = RocCurve(
            candidate.id,
            false_positive,
            true_positive,
            candidate.metrics.roc_auc,
        )
        directory = out_dir / candidate.id
        directory.mkdir(parents=True)
        positive = POSITIVE_NAMES[candidate.label]
        render_confusion(
            directory / "confusion.png",
            candidate.confusion,
            title=candidate.id,
            positive=positive,
            negative=f"not {positive}",
        )
        render_roc(directory / "roc.png", [curves[candidate.id]], title=f"{candidate.id} ROC")

    written = len(candidates) * 2
    for label in LABELS:
        group = [candidate.id for candidate in candidates if candidate.label == label]
        render_roc(
            out_dir / f"roc-{label.lower()}.png",
            [curves[candidate_id] for candidate_id in group],
            title=f"{label} ROC",
        )
        written += 1
    controls = [candidate.id for candidate in candidates if candidate.control]
    if len(controls) > 1:
        render_roc(
            out_dir / "roc-control-ablation.png",
            [curves[candidate_id] for candidate_id in controls],
            title="Encoding ablation ROC",
        )
        written += 1
    return written


def _limit_workers() -> None:
    """Pin the thread pools of the processes ``Parallel`` spawns.

    ``average_precision_score`` is not the bottleneck on its own, but a worker
    that imports numpy after being spawned reads its limit from the environment,
    so without this every worker opens a full-width pool of its own.
    """
    for variable in THREAD_ENVIRONMENT:
        os.environ[variable] = str(BLAS_THREADS)
