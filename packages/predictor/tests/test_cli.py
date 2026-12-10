"""Behaviour of the predictor CLI at its ``main`` seam."""

import logging
from collections.abc import Sequence
from pathlib import Path

import pytest
from comp309.lib.logging import LogVerbosity
from comp309.predictor import cli
from comp309.predictor.cli import main
from comp309.predictor.stages import Stage


@pytest.fixture(autouse=True)
def logging_calls(monkeypatch: pytest.MonkeyPatch) -> list[LogVerbosity]:
    """Record the CLI's logging setup instead of configuring the test's own output."""
    calls: list[LogVerbosity] = []
    monkeypatch.setattr(cli, "setup_logging", lambda *, verbosity: calls.append(verbosity))
    return calls


def _stage(name: str, calls: list[str]) -> Stage:
    def run() -> None:
        calls.append(name)

    return Stage(name=name, description=f"{name} stage", run=run)


def _stages(calls: list[str]) -> tuple[Stage, ...]:
    return (_stage("clean", calls), _stage("explore", calls))


def test_configures_project_debug_logging(logging_calls: list[LogVerbosity]) -> None:
    """Show the stages' summaries and warnings without every dependency's debug noise."""
    main([], stages=())

    assert logging_calls == [LogVerbosity.PROJECT_DEBUG]


def test_empty_registry_lists_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    """Say so instead of crashing: listing computes a column width from the stage names."""
    main([], stages=())

    assert capsys.readouterr().out == "No stages registered.\n"


def test_listing_shows_stages_in_registry_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Show the pipeline order: the registry is the only place it is defined."""
    main([], stages=_stages([]))

    out = capsys.readouterr().out
    assert "Available pipeline stages" in out
    assert "Stage" in out
    assert "Description" in out
    assert "clean" in out
    assert "explore" in out
    assert "clean stage" in out
    assert out.index("clean") < out.index("explore")


def test_named_stage_runs_only_that_stage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Run one stage alone, so a rerun does not redo the whole chain."""
    calls: list[str] = []

    with caplog.at_level(logging.INFO):
        main(["clean"], stages=_stages(calls))

    assert calls == ["clean"]
    assert caplog.messages == ["Running clean..."]
    assert [record.levelno for record in caplog.records] == [logging.INFO]


def test_all_runs_every_stage_in_order(caplog: pytest.LogCaptureFixture) -> None:
    """Run the chain in registry order, because each stage reads the previous one's artifact."""
    calls: list[str] = []

    with caplog.at_level(logging.INFO):
        main(["--all"], stages=_stages(calls))

    assert calls == ["clean", "explore"]
    assert caplog.messages == ["Running clean...", "Running explore..."]


def test_unknown_stage_exits_with_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fail loudly on a typo rather than exiting successfully having run nothing."""
    with pytest.raises(SystemExit) as excinfo:
        main(["missing"], stages=_stages([]))

    assert excinfo.value.code == 2
    assert "unknown stage: missing" in capsys.readouterr().err


def test_stage_name_and_all_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refuse the ambiguous invocation instead of silently picking one of the two."""
    with pytest.raises(SystemExit) as excinfo:
        main(["clean", "--all"], stages=_stages([]))

    assert excinfo.value.code == 2
    assert "--all: not allowed with argument STAGE" in capsys.readouterr().err


def test_empty_chain_creates_no_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave directory creation to the stages, so the CLI cannot invent artifact paths."""
    monkeypatch.chdir(tmp_path)

    main(["--all"], stages=())

    assert list(tmp_path.iterdir()) == []


def test_chain_stops_at_the_first_failing_stage() -> None:
    """Stop the chain, so later stages do not run against the artifact that failed to appear."""
    calls: list[str] = []

    def fail() -> None:
        calls.append("fail")
        raise RuntimeError("boom")

    stages: Sequence[Stage] = (
        Stage(name="bad", description="fails", run=fail),
        _stage("later", calls),
    )

    with pytest.raises(RuntimeError, match="boom"):
        main(["--all"], stages=stages)

    assert calls == ["fail"]
