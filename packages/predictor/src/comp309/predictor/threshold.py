"""The served decision threshold: how it is chosen, and what it scores.

ADR 0010 fixes the rule. One cutoff per candidate, maximizing F1 on predictions the
candidate did not fit on, scanned over every distinct probability so the choice matches
the API's ``probability >= threshold`` test exactly. A tie breaks toward the lower cutoff,
which calls more rows positive, so the rule has one answer rather than two.

The cutoff is a fitted statistic, so stage 5 selects it from out-of-fold predictions and
records it; this module holds the rule rather than either stage, because a stage's
identity is its order in the chain and the rule outlives the stage that first needed it.
"""

from dataclasses import dataclass

import numpy as np
from comp309.predictor.evaluation import BoolArray, FloatArray

__all__ = ("Choice", "f1_at", "select_threshold")


@dataclass(frozen=True)
class Choice:
    """The cutoff the scan selected, and the evidence that it was the best one."""

    threshold: float
    """The probability at or above which a row is called positive."""
    f1: float
    """The F1 the cutoff scored on the rows it was selected from."""
    flagged_rate: float
    """The share of those rows the cutoff calls positive."""


def f1_at(target: BoolArray, probabilities: FloatArray, threshold: float) -> float:
    """Return positive-class F1 when every row at or above ``threshold`` is called positive."""
    predicted = probabilities >= threshold
    positive = target.astype(bool)
    true_positive = int(np.count_nonzero(predicted & positive))
    if true_positive == 0:
        return 0.0
    return 2 * true_positive / (int(np.count_nonzero(predicted)) + int(np.count_nonzero(positive)))


def select_threshold(target: BoolArray, probabilities: FloatArray) -> Choice:
    """Return the cutoff that maximizes F1, scanning every distinct probability.

    A candidate cutoff is one of the observed probabilities, because the API calls a row
    positive at ``probability >= threshold``: a value between two observed probabilities
    predicts exactly what the lower of them predicts, so the scan visits each distinct
    prediction vector once. Ties keep the first, lowest, cutoff the ascending scan meets.

    :raises ValueError: When the rows carry no positive, because F1 is undefined there and
        a cutoff chosen against an empty positive class would serve a model nobody scored.
    """
    positive = target.astype(bool)
    positives = int(np.count_nonzero(positive))
    if positives == 0:
        raise ValueError("no positive rows to select a threshold against")

    order = np.argsort(probabilities, kind="stable")
    ranked = positive[order]
    # ``true_positive[i]`` counts positives at or above ``ranked[i]``; equal probabilities
    # share the last of their run, which is the row the API's ``>=`` test includes.
    true_positive = np.cumsum(ranked[::-1])[::-1]
    values, first = np.unique(probabilities[order], return_index=True)
    predicted = probabilities.size - first
    f1 = 2 * true_positive[first] / (predicted + positives)

    best = int(np.argmax(f1))
    return Choice(
        threshold=float(values[best]),
        f1=float(f1[best]),
        flagged_rate=float(predicted[best] / probabilities.size),
    )
