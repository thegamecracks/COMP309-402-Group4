"""ADR 0001's exclusion rule and label derivation.

One implementation, because two stages depend on it: stage 1 picks the frame its
rates are computed on, and stage 2 writes that frame to disk. Restating the rule
in either stage would let the cleaning stage drift from the rule accepted in #4,
which ``docs/data/dataset.md`` §3.2 fixes and ``docs/build/pipeline.md`` forbids
re-deriving.
"""

from typing import Final

import pandas as pd

PARTICIPANTS: Final = ("AUTOMOBILE", "MOTORCYCLE", "PASSENGER", "BICYCLE", "PEDESTRIAN")
"""The five participant flags, in `dataset.md` §3.1 order."""

LABEL: Final = "VRU"
"""The primary label: 1 when a cyclist or pedestrian was involved."""

SECONDARY_LABEL: Final = "BICYCLE_LABEL"
"""The secondary label of `dataset.md` §3.2, modelled beside the primary one."""

NOT_REPORTED: Final = "N/R"
LOCATION_SENTINEL: Final = "NSA"

BLANK_PARTICIPANT_FLAG: Final = "blank_participant_flag"
NOT_REPORTED_FLAG: Final = "not_reported"
NO_LOCATION: Final = "no_location"


def exclusion_reasons(raw: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per ADR 0001 exclusion, so each can be counted alone.

    The three exclusions overlap, so the mask that removes rows is their union
    rather than their sum; stage 2 reports both numbers.
    """
    participants = raw.loc[:, list(PARTICIPANTS)]
    return pd.DataFrame(
        {
            BLANK_PARTICIPANT_FLAG: participants.isna().any(axis=1),
            NOT_REPORTED_FLAG: (participants == NOT_REPORTED).any(axis=1),
            NO_LOCATION: raw["NEIGHBOURHOOD_158"] == LOCATION_SENTINEL,
        },
        index=raw.index,
    )


def add_labels(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive the two labels from the participant flags already on the frame."""
    labelled = frame.copy()
    cyclist = labelled["BICYCLE"] == "YES"
    pedestrian = labelled["PEDESTRIAN"] == "YES"
    labelled[LABEL] = (cyclist | pedestrian).astype(int)
    labelled[SECONDARY_LABEL] = cyclist.astype(int)
    return labelled


def kept_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the exclusion rule and derive the labels; every other column survives."""
    reasons = exclusion_reasons(raw)
    return add_labels(raw.loc[~reasons.any(axis=1)])
