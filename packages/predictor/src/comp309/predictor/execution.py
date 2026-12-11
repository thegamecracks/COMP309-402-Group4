"""The worker and thread limits stages 5 and 6 fit and score under.

Both stages fan their per-candidate work out over ``joblib``, so both need the
same answer to "how many workers, and how many linear-algebra threads does each
get". Stage 5 recorded it in ``metrics.json``'s ``execution`` block and stage 6
imported it from stage 5, which made stage order the import graph; it lives here
instead, and the two stages read it downward.

``docs/build/pipeline.md`` §Conventions and
``docs/adr/0006-fitted-artifacts-are-not-byte-stable.md`` say why the counts are
recorded next to the scores they were measured under.
"""

import os
from typing import Final

__all__ = ("BLAS_THREADS", "N_JOBS", "THREAD_ENVIRONMENT", "limit_workers")

N_JOBS: Final = max(1, min(8, os.process_cpu_count() or 1))
"""Candidates fitted at once, capped so a wide host is not oversubscribed."""

BLAS_THREADS: Final = 1
"""Linear algebra threads per fit, in this process and in every worker it spawns."""

THREAD_ENVIRONMENT: Final = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
"""Variables a worker process reads when it imports numpy, one thread pool per backend."""


def limit_workers() -> None:
    """Pin the thread pools of the processes ``Parallel`` spawns.

    The ``threadpool_limits`` context stage 5 enters governs this process, but it
    cannot reach a worker that imports numpy after being spawned, so each worker
    reads its limit from the environment instead. Without this every worker opens
    a full-width pool of its own and the run spends its time in contention rather
    than in the fits.
    """
    for variable in THREAD_ENVIRONMENT:
        os.environ[variable] = str(BLAS_THREADS)
