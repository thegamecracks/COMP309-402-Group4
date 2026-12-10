"""The shared logging setup at its ``setup_logging`` seam.

The two levels are independent settings rather than one ordered verbosity, so these
tests pin the pair a caller can ask for and what each of them governs: this project's
own loggers, or every logger that inherits from the root.
"""

import logging
from collections.abc import Iterator

import pytest
from comp309.lib import logging as logging_module
from comp309.lib.logging import PROJECT_PACKAGE, setup_logging

UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")


@pytest.fixture(autouse=True)
def restored_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Leave the process's logging configuration exactly as the test found it.

    ``setup_logging`` edits global state, and pytest's own capture installs handlers
    of its own, so a test that leaked either would change every test after it.
    """
    root = logging.getLogger()
    watched = [
        root,
        logging.getLogger(PROJECT_PACKAGE),
        *(logging.getLogger(name) for name in UVICORN_LOGGERS),
    ]
    saved = [(logger.level, logger.propagate, list(logger.handlers)) for logger in watched]
    monkeypatch.setattr(logging_module, "_handler", None)
    root.handlers.clear()

    yield

    for logger, (level, propagate, handlers) in zip(watched, saved, strict=True):
        logger.setLevel(level)
        logger.propagate = propagate
        logger.handlers[:] = handlers


def _effective(name: str) -> int:
    """Resolve the level a logger ends up logging at once inheritance is applied."""
    return logging.getLogger(name).getEffectiveLevel()


def test_project_debug_does_not_widen_the_dependencies() -> None:
    """Show this project's debug lines while a dependency stays at warnings only."""
    setup_logging(root_level=logging.WARNING, project_level=logging.DEBUG)

    assert logging.getLogger().level == logging.WARNING
    assert _effective("comp309.predictor.stages.clean") == logging.DEBUG
    assert _effective("matplotlib.category") == logging.WARNING


def test_the_root_level_can_be_wider_than_the_project_level() -> None:
    """The settings do not move together: a quiet project under a talkative root works."""
    setup_logging(root_level=logging.INFO, project_level=logging.WARNING)

    assert _effective("comp309.api.app") == logging.WARNING
    assert _effective("httpx") == logging.INFO


def test_the_defaults_show_warnings_only() -> None:
    """Inherit the root's warnings rather than choosing a level, when nothing is asked for."""
    setup_logging()

    assert logging.getLogger(PROJECT_PACKAGE).level == logging.NOTSET
    assert _effective("comp309.predictor.cli") == logging.WARNING
    assert _effective("sklearn") == logging.WARNING


def test_a_second_call_relevels_without_installing_a_second_handler() -> None:
    """Reconfigure a running process: the levels follow the last call, the output stays single."""
    setup_logging(project_level=logging.DEBUG)
    installed = len(logging.getLogger().handlers)

    setup_logging(project_level=logging.INFO)

    assert len(logging.getLogger().handlers) == installed
    assert _effective("comp309.predictor.cli") == logging.INFO


def test_uvicorn_loggers_hand_their_records_to_the_root_logger() -> None:
    """Keep uvicorn's output on one handler, so a request is not logged twice."""
    setup_logging()

    for name in UVICORN_LOGGERS:
        assert logging.getLogger(name).handlers == []
        assert logging.getLogger(name).propagate is True
