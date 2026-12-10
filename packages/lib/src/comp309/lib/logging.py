"""Handle logging configuration.

Derived from QuickTicket and the discord.utils module in discord.py 2.7.1.

https://github.com/thegamecracks/quickticket/blob/d7a8623ced3c1d57f6706d33007ee8b05417ff4f/backend/src/quickticket/logging.py

"""

import logging
import os
import sys
from enum import IntEnum
from functools import cache
from pathlib import Path
from typing import ClassVar, Final, TextIO

from rich.console import Console
from rich.logging import RichHandler

__all__ = ("LogVerbosity", "console", "setup_logging")

PROJECT_PACKAGE: Final = __name__.partition(".")[0]
"""The log namespace every ``comp309`` distribution shares, such as ``comp309.predictor``."""

_handler: logging.Handler | None = None
"""The handler installed on the root logger, kept so a second call cannot duplicate output."""


class LogVerbosity(IntEnum):
    """How much log output to show, from this package and its dependencies."""

    MINIMAL = 0
    """Only show warning logs and errors."""
    PROJECT_INFO = 1
    """Show info logs from this package."""
    GLOBAL_INFO = 2
    """Show info logs from all packages."""
    PROJECT_DEBUG = 3
    """Show debug logs from this package."""
    GLOBAL_DEBUG = 4
    """Show debug logs from all dependencies. Very noisy!"""


def setup_logging(*, verbosity: LogVerbosity) -> None:
    """Configure the root logger and hand uvicorn's loggers to it.

    Safe to call more than once: the handler is installed on the first call, and every
    call re-applies the levels, so a later call can change the verbosity.

    :param verbosity: How much log output to show.
    """
    root_level = logging.WARNING
    project_level = logging.NOTSET

    if verbosity >= LogVerbosity.PROJECT_INFO:
        project_level = logging.INFO
    if verbosity >= LogVerbosity.GLOBAL_INFO:
        root_level = logging.INFO
    if verbosity >= LogVerbosity.PROJECT_DEBUG:
        project_level = logging.DEBUG
    if verbosity >= LogVerbosity.GLOBAL_DEBUG:
        root_level = logging.DEBUG

    logging.getLogger().setLevel(root_level)
    _setup_handler()

    # This module lives in ``comp309.lib``, but the project spans every ``comp309``
    # subpackage, so the level has to reach the predictor and the API too.
    logging.getLogger(PROJECT_PACKAGE).setLevel(project_level)

    # Override uvicorn's default loggers (https://uvicorn.dev/concepts/logging/)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        log = logging.getLogger(name)
        log.handlers.clear()
        log.propagate = True


def _setup_handler() -> None:
    """Install the log handler on the root logger once per process."""
    global _handler  # noqa: PLW0603
    if _handler is not None:
        return

    if _is_docker():
        handler = logging.StreamHandler()
        if _stream_supports_colour(handler.stream):
            formatter = _ColourFormatter()
        else:
            formatter = logging.Formatter(
                "[{asctime}] [{levelname:<8}] {name}: {message}",
                datefmt="%Y-%m-%d %H:%M:%S",
                style="{",
            )
    else:
        handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            tracebacks_suppress=[
                "fastapi",
                "starlette",
            ],
            log_time_format="[%Y-%m-%d %H:%M:%S]",
        )
        formatter = logging.Formatter(
            fmt="{message}",
            datefmt="[%Y-%m-%d %H:%M:%S]",
            style="{",
        )

    handler.setFormatter(formatter)
    logging.getLogger().addHandler(handler)
    _handler = handler


def _stream_supports_colour(stream: TextIO) -> bool:
    """Return whether ANSI colour codes should be written to ``stream``.

    Honours the ``FORCE_COLOR`` and ``NO_COLOR`` environment variables.

    :param stream: The stream the log handler writes to.
    :returns: Whether colour output is supported.
    """
    # https://force-color.org/
    if os.getenv("FORCE_COLOR"):
        return True
    if os.getenv("NO_COLOR"):
        return False

    is_a_tty = hasattr(stream, "isatty") and stream.isatty()

    # Pycharm and Vscode support colour in their inbuilt editors
    if "PYCHARM_HOSTED" in os.environ or os.environ.get("TERM_PROGRAM") == "vscode":
        return is_a_tty

    if sys.platform != "win32":
        # Docker does not consistently have a tty attached to it
        return is_a_tty or _is_docker()

    # ANSICON checks for things like ConEmu
    # WT_SESSION checks if this is Windows Terminal
    return is_a_tty and ("ANSICON" in os.environ or "WT_SESSION" in os.environ)


@cache
def _is_docker() -> bool:
    """Return whether this process is running inside a Docker container."""
    path = Path("/proc/self/cgroup")
    return Path("/.dockerenv").exists() or (
        path.is_file() and any("docker" in line for line in path.open())
    )


console = Console(
    # HACK: in docker, compensate for docker compose's prefix
    width=int(os.getenv("COLUMNS") or 148) - (28 * _is_docker()),
    soft_wrap=_is_docker(),
)
"""The console command output is written to, shared with the log handler's output."""


class _ColourFormatter(logging.Formatter):
    # ANSI codes are a bit weird to decipher if you're unfamiliar with them, so here's a refresher
    # It starts off with a format like \x1b[XXXm where XXX is a semicolon separated list of commands
    # The important ones here relate to colour.
    # 30-37 are black, red, green, yellow, blue, magenta, cyan and white in that order
    # 40-47 are the same except for the background
    # 90-97 are the same but "bright" foreground
    # 100-107 are the same as the bright ones but for the background.
    # 1 means bold, 2 means dim, 0 means reset, and 4 means underline.

    LEVEL_COLOURS: ClassVar[list[tuple[int, str]]] = [
        (logging.DEBUG, "\x1b[40;1m"),
        (logging.INFO, "\x1b[34;1m"),
        (logging.WARNING, "\x1b[33;1m"),
        (logging.ERROR, "\x1b[31m"),
        (logging.CRITICAL, "\x1b[41m"),
    ]

    FORMATS: ClassVar[dict[int, logging.Formatter]] = {
        level: logging.Formatter(
            fmt=(
                f"\x1b[30;1m%(asctime)s\x1b[0m {colour}%(levelname)-8s\x1b[0m "
                f"\x1b[35m%(name)s\x1b[0m %(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        for level, colour in LEVEL_COLOURS
    }

    def format(self, record: logging.LogRecord) -> str:
        formatter = self.FORMATS.get(record.levelno)
        if formatter is None:
            formatter = self.FORMATS[logging.DEBUG]

        # Override the traceback to always print in red
        if record.exc_info:
            text = formatter.formatException(record.exc_info)
            record.exc_text = f"\x1b[31m{text}\x1b[0m"

        output = formatter.format(record)

        # Remove the cache layer
        record.exc_text = None
        return output
