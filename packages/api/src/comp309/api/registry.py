"""The served registry: the manifest stage 6 writes, loaded once per process."""

import logging
from functools import cache
from pathlib import Path
from typing import Final

from comp309.predictor.evaluation import MANIFEST_FILE, Manifest

log = logging.getLogger(__name__)

MANIFEST_PATH: Final = Path("models", MANIFEST_FILE)
"""The registry stage 6 writes, relative to the repository root (`docs/build/layout.md`)."""


@cache
def manifest() -> Manifest | None:
    """Load the registry once, treating an unbuilt one as absent rather than fatal."""
    if not MANIFEST_PATH.is_file():
        log.warning(
            "Model manifest not found at %s; run `uv run comp309-predictor evaluate`.",
            MANIFEST_PATH,
        )
        return None
    return Manifest.model_validate_json(MANIFEST_PATH.read_bytes())
