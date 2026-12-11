"""ADR 0001's exclusion rule and label derivation.

One implementation, because two stages depend on it: stage 1 picks the frame its
rates are computed on, and stage 2 writes that frame to disk. Restating the rule
in either stage would let the cleaning stage drift from the rule accepted in #4,
which ``docs/data/dataset.md`` §3.2 fixes and ``docs/build/pipeline.md`` forbids
re-deriving.

The ``REASON_*`` names are the columns :func:`exclusion_reasons` returns, and
stage 2 uses them as its stats field names, so a rename is a loud error rather
than a silently unmatched string.
"""

from typing import Final

import pandas as pd

__all__ = (
    "LABEL",
    "LOCATION_SENTINEL",
    "NOT_REPORTED",
    "PARTICIPANTS",
    "POSITIVE_NAMES",
    "REASON_BLANK_FLAG",
    "REASON_NOT_REPORTED",
    "REASON_NO_LOCATION",
    "SECONDARY_LABEL",
    "add_labels",
    "exclusion_reasons",
    "kept_frame",
)

PARTICIPANTS: Final = ("AUTOMOBILE", "MOTORCYCLE", "PASSENGER", "BICYCLE", "PEDESTRIAN")
"""The five participant flags, in `dataset.md` §3.1 order."""

LABEL: Final = "VRU"
"""The primary label: 1 when a cyclist or pedestrian was involved."""

SECONDARY_LABEL: Final = "BICYCLE"
"""The secondary label of `dataset.md` §3.2, modelled beside the primary one.

It carries the participant flag's own name because :func:`add_labels` consumes the
flags it derives from, so no frame holds a raw ``BICYCLE`` beside the label
(`docs/adr/0009-name-the-cyclist-label-bicycle.md`).
"""

POSITIVE_NAMES: Final = {LABEL: "VRU", SECONDARY_LABEL: "BICYCLE"}
"""The positive class name per label, as `docs/build/api.md` reports a decision."""

NOT_REPORTED: Final = "N/R"
LOCATION_SENTINEL: Final = "NSA"

REASON_BLANK_FLAG: Final = "blank_participant_flag"
REASON_NOT_REPORTED: Final = "not_reported"
REASON_NO_LOCATION: Final = "no_location"


def exclusion_reasons(raw: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per ADR 0001 exclusion, so each can be counted alone.

    The three exclusions overlap, so the mask that removes rows is their union
    rather than their sum; stage 2 reports both numbers.
    """
    participants = raw.loc[:, list(PARTICIPANTS)]
    return pd.DataFrame(
        {
            REASON_BLANK_FLAG: participants.isna().any(axis=1),
            REASON_NOT_REPORTED: (participants == NOT_REPORTED).any(axis=1),
            REASON_NO_LOCATION: raw["NEIGHBOURHOOD_158"] == LOCATION_SENTINEL,
        },
        index=raw.index,
    )


def add_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the two labels from the participant flags, consuming the flags.

    The flags leave in the same step that reads them, so the returned frame never
    holds a raw ``BICYCLE`` beside the derived label of the same name. A caller that
    needs the flags counts them before calling this (`ADR 0009`).
    """
    cyclist = frame["BICYCLE"] == "YES"
    pedestrian = frame["PEDESTRIAN"] == "YES"
    labelled = frame.drop(columns=list(PARTICIPANTS))
    labelled[LABEL] = (cyclist | pedestrian).astype(int)
    labelled[SECONDARY_LABEL] = cyclist.astype(int)
    return labelled


def kept_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the exclusion rule and derive the labels.

    The participant flags are consumed by the derivation and do not survive; every
    other column does.
    """
    reasons = exclusion_reasons(raw)
    return add_labels(raw.loc[~reasons.any(axis=1)])
