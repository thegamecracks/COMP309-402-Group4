"""The served cutoff rule: which probability the F1 scan picks, and why it is the best one."""

import numpy as np
import pytest
from comp309.predictor.threshold import Choice, f1_at, select_threshold
from sklearn.metrics import f1_score


def _scores(pairs: list[tuple[float, bool]]) -> tuple[np.ndarray, np.ndarray]:
    """Split ``(probability, label)`` pairs into the arrays the scan takes."""
    probabilities = np.array([probability for probability, _ in pairs], dtype=np.float64)
    target = np.array([label for _, label in pairs], dtype=bool)
    return target, probabilities


def test_the_scan_matches_a_brute_force_search_over_every_threshold() -> None:
    """The incremental scan and a per-threshold F1 must agree, or the shortcut is wrong."""
    target, probabilities = _scores(
        [
            (0.90, True),
            (0.80, False),
            (0.70, True),
            (0.60, False),
            (0.50, True),
            (0.40, False),
            (0.30, False),
            (0.20, True),
            (0.10, False),
            (0.05, False),
        ],
    )

    choice = select_threshold(target, probabilities)

    best = max(
        f1_score(target, probabilities >= cutoff, zero_division=0)
        for cutoff in np.unique(probabilities)
    )
    assert choice.f1 == pytest.approx(best)


def test_the_scan_returns_one_of_the_observed_probabilities() -> None:
    """A cutoff between two observed probabilities predicts what the lower one predicts."""
    target, probabilities = _scores([(0.9, True), (0.4, False), (0.3, True), (0.2, False)])

    assert select_threshold(target, probabilities).threshold in set(probabilities)


def test_a_tie_breaks_toward_the_lower_cutoff() -> None:
    """Two cutoffs with the same F1 differ in recall, and the rule picks the wider one."""
    # 0.9 scores 2/3 (one true positive of two predicted); 0.1 scores 4/6 (both positives
    # of four predicted). The lower cutoff is the one that calls more rows positive.
    target, probabilities = _scores(
        [(0.9, True), (0.8, False), (0.7, False), (0.1, True)],
    )

    choice = select_threshold(target, probabilities)

    assert choice.threshold == pytest.approx(0.1)
    assert choice.f1 == pytest.approx(2 / 3)


def test_the_flagged_share_counts_the_rows_at_or_above_the_cutoff() -> None:
    """The API calls a row positive at ``probability >= threshold``, and so does the scan."""
    target, probabilities = _scores(
        [(0.9, True), (0.8, True), (0.7, False), (0.1, False)],
    )

    choice = select_threshold(target, probabilities)

    assert choice == Choice(threshold=0.8, f1=1.0, flagged_rate=0.5)


def test_a_single_probability_is_the_only_cutoff() -> None:
    """A model that scores every row alike has one operating point, not none."""
    target, probabilities = _scores([(0.3, True), (0.3, False), (0.3, False)])

    choice = select_threshold(target, probabilities)

    assert choice.threshold == pytest.approx(0.3)
    assert choice.f1 == pytest.approx(2 * 1 / (3 + 1))
    assert choice.flagged_rate == pytest.approx(1.0)


def test_rows_without_a_positive_are_refused() -> None:
    """F1 is undefined with no positive class, so there is no cutoff to select."""
    target, probabilities = _scores([(0.9, False), (0.1, False)])

    with pytest.raises(ValueError, match="no positive rows"):
        select_threshold(target, probabilities)


def test_f1_at_scores_the_rows_the_cutoff_calls_positive() -> None:
    """The per-fold diagnostic uses the same rule as the scan, so the two cannot disagree."""
    target, probabilities = _scores([(0.9, True), (0.6, False), (0.4, True), (0.1, False)])

    assert f1_at(target, probabilities, 0.5) == pytest.approx(0.5)
    assert f1_at(target, probabilities, 0.95) == 0.0
