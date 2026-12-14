"""Stage 6 — score every bundle on the locked test partition and publish the comparison."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Final

import imblearn
import numpy as np
import pandas as pd
import sklearn
from comp309.predictor.artifacts import (
    COMPARISON_FILE,
    EVALUATION_FILE,
    FIGURES_DIR,
    MANIFEST_FILE,
    METRICS_FILE,
    MODELS_DIR,
    PROCESSED_DIR,
    TEST_FILE,
    TEST_ROWS_FILE,
    TRAIN_FILE,
    staging_dir,
)
from comp309.predictor.columns import FEATURE_COLUMNS
from comp309.predictor.evaluation import (
    DECISION_THRESHOLD,
    Bootstrap,
    CandidateEvaluation,
    Confusion,
    Degeneracy,
    Evaluation,
    Floor,
    Interval,
    LabelSummary,
    LockedTest,
    Manifest,
    ManifestModel,
    ModelMetrics,
    ThresholdScores,
    ablation_pair,
    bootstrap_scores,
    confusion_at,
    degeneracy,
    floor_scores,
    importances,
    interval,
    positive_probabilities,
    ranking_scores,
    threshold_scores,
)
from comp309.predictor.execution import N_JOBS, pinned
from comp309.predictor.figures import apply_style
from comp309.predictor.label import LABEL, POSITIVE_NAMES, SECONDARY_LABEL
from comp309.predictor.lock import RANDOM_STATE, SplitStats, verify
from comp309.predictor.metrics import (
    CandidateRecord,
    Metrics,
    MetricsError,
    read,
)
from comp309.predictor.model import ModelBundle
from comp309.predictor.report import (
    RocCurve,
    render_comparison,
    render_confusion,
    render_roc,
    roc_curve,
)
from comp309.predictor.rows import SAMPLE_SIZE, TestRows, sample_rows
from comp309.predictor.serving import load_bundles
from joblib import Parallel, delayed

__all__ = ("run",)

log = logging.getLogger(__name__)

EVALUATE_DIR: Final = "evaluate"
"""Stage 6's figures live in their own directory, replaced as a whole on every run."""

BOOTSTRAP_DRAWS: Final = 1000
"""Resamples per candidate; enough for a 95% interval to resolve the candidates that matter."""

LABELS: Final = (LABEL, SECONDARY_LABEL)

FLOOR_MULTIPLES: Final = (2, 4)
"""Precision floors, as multiples of the label's positive rate, for the report's policy table."""


@dataclass(frozen=True)
class Measured:
    """One candidate's scores at both operating points, before the bootstrap fills in."""

    metrics: ModelMetrics
    """The reference scores, at `DECISION_THRESHOLD`."""
    tuned: ThresholdScores
    """The threshold-dependent scores at the candidate's served cutoff."""
    confusion: Confusion
    """The reference confusion matrix."""
    confusion_at_threshold: Confusion
    """The confusion matrix the API's decision reproduces."""
    floors: tuple[Floor, ...]
    """The precision floors this candidate reaches, and what each costs in recall."""


def run(
    *,
    processed_dir: Path = PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Read the locked test partition, score every bundle, and publish the report."""
    started = perf_counter()
    locked = verify(TEST_FILE, processed_dir)
    source, stats, test_sha256 = locked.path, locked.stats, locked.sha256
    metrics = _read_metrics(stats, models_dir)

    records = metrics.candidates
    ids = [record.id for record in records]
    bundles = _load_bundles(ids, models_dir)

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
    sampled = sample_rows(test, count=SAMPLE_SIZE, seed=RANDOM_STATE)
    test_rows = TestRows(test=locked, seed=RANDOM_STATE, sampled=len(sampled), rows=sampled)
    log.info(
        "evaluate: sampled %s of %s test rows (seed %s), %s of them %s positives",
        len(sampled),
        f"{len(test):,}",
        RANDOM_STATE,
        sum(1 for row in sampled if row.VRU),
        LABEL,
    )

    controls = sum(1 for record in records if record.tier == "none")
    log.info(
        "evaluate: scoring %s bundles (%s tier cells + %s baseline cells)",
        len(records),
        len(records) - controls,
        controls,
    )
    validation = {record.id: record.cv_scores.average_precision for record in records}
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
    manifest = _manifest(evaluation)

    started_figures = perf_counter()
    with staging_dir(figures_dir) as staging:
        target = staging / EVALUATE_DIR
        target.mkdir()
        count = _write_figures(target, candidates, probabilities, targets)
        published = figures_dir / EVALUATE_DIR
        if published.exists():
            shutil.rmtree(published)
        target.replace(published)
    log.info(
        "evaluate: wrote %s figures under %s/ (%.1fs)",
        count,
        published,
        perf_counter() - started_figures,
    )

    with staging_dir(models_dir) as output:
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
        (output / TEST_ROWS_FILE).write_text(
            test_rows.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        for filename in (EVALUATION_FILE, MANIFEST_FILE, COMPARISON_FILE, TEST_ROWS_FILE):
            (output / filename).replace(models_dir / filename)
            log.debug("evaluate: published %s", models_dir / filename)
    log.info(
        "evaluate: published %s, %s, %s, and %s under %s/",
        COMPARISON_FILE,
        MANIFEST_FILE,
        EVALUATION_FILE,
        TEST_ROWS_FILE,
        models_dir,
    )
    log.info(
        "evaluate: evaluated %s candidates in %.1fs",
        len(candidates),
        perf_counter() - started,
    )


def _read_metrics(stats: SplitStats, models_dir: Path) -> Metrics:
    """Read stage 5's metrics and check they describe the training split stage 4 locked."""
    path = models_dir / METRICS_FILE
    metrics = read(path)
    if metrics.train_sha256 != stats.sha256[TRAIN_FILE]:
        raise MetricsError(
            f"{path} was measured on a different {TRAIN_FILE} than the lock names. "
            "Run `uv run comp309-predictor train` again.",
        )
    return metrics


def _load_bundles(ids: list[str], models_dir: Path) -> dict[str, ModelBundle]:
    """Load one bundle per published candidate, and refuse one fitted on other inputs."""
    bundles = load_bundles(ids, models_dir)
    for candidate_id, bundle in bundles.items():
        if bundle.features != FEATURE_COLUMNS:
            raise RuntimeError(
                f"{candidate_id}.pkl was fitted on {bundle.features}, but stage 3 writes "
                f"{FEATURE_COLUMNS}. Run `uv run comp309-predictor train` again.",
            )
    log.debug(
        "evaluate: loaded %s bundles, each fitted on %s inputs",
        len(bundles),
        len(FEATURE_COLUMNS),
    )
    return bundles


def _score_all(
    records: tuple[CandidateRecord, ...],
    bundles: dict[str, ModelBundle],
    test: pd.DataFrame,
    targets: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, Measured]]:
    """Score every bundle on the locked rows and log each candidate as it finishes."""
    probabilities: dict[str, np.ndarray] = {}
    measured: dict[str, Measured] = {}
    features = test[list(FEATURE_COLUMNS)]
    for record in records:
        candidate_id = record.id
        target = targets[record.label]
        scored = positive_probabilities(bundles[candidate_id].pipeline, features)
        probabilities[candidate_id] = scored

        precision, recall, f1 = threshold_scores(target, scored)
        average_precision, roc_auc = ranking_scores(target, scored)
        tuned = _tuned(record, scored, target)
        # The interval needs the bootstrap, so the point estimate stands in until it runs.
        measured[candidate_id] = Measured(
            metrics=ModelMetrics(
                precision=precision,
                recall=recall,
                f1=f1,
                average_precision=average_precision,
                average_precision_ci=Interval(low=average_precision, high=average_precision),
                roc_auc=roc_auc,
            ),
            tuned=tuned,
            confusion=confusion_at(target, scored),
            confusion_at_threshold=confusion_at(target, scored, threshold=record.threshold),
            floors=floor_scores(
                target,
                scored,
                [multiple * float(target.mean()) for multiple in FLOOR_MULTIPLES],
            ),
        )
        log.info(
            "evaluate: scored %s (AP %.4f, ROC AUC %.4f; F1 %.4f at 0.5, %.4f at %.3f)",
            candidate_id,
            average_precision,
            roc_auc,
            f1,
            tuned.f1,
            record.threshold,
        )
        for name, confusion in (
            (f"{DECISION_THRESHOLD}", measured[candidate_id].confusion),
            (f"{record.threshold:.3f}", measured[candidate_id].confusion_at_threshold),
        ):
            log.debug(
                "evaluate:   at %s tp=%s fp=%s tn=%s fn=%s",
                name,
                confusion.true_positive,
                confusion.false_positive,
                confusion.true_negative,
                confusion.false_negative,
            )
    return probabilities, measured


def _bootstrap_all(
    ids: list[str],
    records: tuple[CandidateRecord, ...],
    probabilities: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Draw every candidate's bootstrap distribution, one worker per candidate."""
    with pinned():
        return dict(
            Parallel(n_jobs=N_JOBS, batch_size=1, return_as="generator_unordered")(
                delayed(_bootstrap)(
                    candidate_id,
                    targets[record.label],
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
    records: tuple[CandidateRecord, ...],
) -> dict[str, Degeneracy]:
    """Flag degenerate pairs within each label, where the scores are comparable."""
    verdicts: dict[str, Degeneracy] = {}
    for label in LABELS:
        group = [record.id for record in records if record.label == label]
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
    record: CandidateRecord,
    measured: dict[str, Measured],
    draws: dict[str, np.ndarray],
    verdicts: dict[str, Degeneracy],
    bundles: dict[str, ModelBundle],
    validation: dict[str, float],
) -> CandidateEvaluation:
    """Assemble one candidate's measurement from the scored row and its bootstrap draws."""
    candidate_id = record.id
    scored = measured[candidate_id]
    verdict = verdicts[candidate_id]
    by_input, by_column = importances(bundles[candidate_id].pipeline, list(FEATURE_COLUMNS))
    return CandidateEvaluation(
        id=candidate_id,
        label=record.label,
        algorithm=record.algorithm,
        tier=record.tier,
        encoding=record.encoding,
        threshold=record.threshold,
        metrics=scored.metrics.model_copy(
            update={"average_precision_ci": interval(draws[candidate_id])},
        ),
        tuned=scored.tuned,
        confusion=scored.confusion,
        confusion_at_threshold=scored.confusion_at_threshold,
        floors=scored.floors,
        cv_average_precision=validation[candidate_id],
        duplicate_of=verdict.duplicate_of,
        near_duplicate_of=verdict.near_duplicate_of,
        max_probability_delta=verdict.max_probability_delta,
        importance=by_input,
        importance_by_column=by_column,
    )


def _tuned(
    record: CandidateRecord,
    probabilities: np.ndarray,
    target: np.ndarray,
) -> ThresholdScores:
    """Return the three threshold-dependent scores at the candidate's served cutoff."""
    precision, recall, f1 = threshold_scores(target, probabilities, threshold=record.threshold)
    return ThresholdScores(precision=precision, recall=recall, f1=f1)


def _manifest(evaluation: Evaluation) -> Manifest:
    """Derive the served registry from the evaluation, ranked within each label."""
    metrics = {candidate.id: candidate.metrics for candidate in evaluation.candidates}
    models: list[ManifestModel] = []
    for label in LABELS:
        group = sorted(
            (candidate for candidate in evaluation.candidates if candidate.label == label),
            key=lambda candidate: -metrics[candidate.id].average_precision,
        )
        models.extend(
            ManifestModel(
                id=candidate.id,
                label=candidate.label,
                algorithm=candidate.algorithm,
                tier=candidate.tier,
                encoding=candidate.encoding,
                threshold=candidate.threshold,
                metrics=metrics[candidate.id],
            )
            for candidate in group
        )
    return Manifest(test=evaluation.test, models=tuple(models))


def _write_figures(
    out_dir: Path,
    candidates: tuple[CandidateEvaluation, ...],
    probabilities: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
) -> int:
    """Draw each candidate's confusion matrix and ROC, plus the per-label overlays."""
    apply_style()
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
            candidate.confusion_at_threshold,
            title=f"{candidate.id} at {candidate.threshold:.3f}",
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
    ablation = [candidate.id for candidate in ablation_pair(candidates)]
    if len(ablation) > 1:
        render_roc(
            out_dir / "roc-encoding-ablation.png",
            [curves[candidate_id] for candidate_id in ablation],
            title="Encoding ablation ROC",
        )
        written += 1
    return written
