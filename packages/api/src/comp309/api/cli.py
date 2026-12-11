"""The ``comp309-api`` entry point: serve the FastAPI app the client posts to."""

import json
import logging
from pathlib import Path

import click
from click import Context

__all__ = ("main", "openapi")

_packages_dir = Path(__file__).parents[4]  # packages/
_packages = [p for p in _packages_dir.iterdir() if (p / "pyproject.toml").exists()]


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: Context) -> None:
    """Start and manage the prediction API."""
    if ctx.invoked_subcommand is not None:
        return

    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "comp309.api.app:app",
        factory=True,
        reload=True,
        reload_dirs=[str(p) for p in _packages],
    )


@main.command()
def openapi() -> None:
    """Print the current OpenAPI schema in JSON format."""
    from comp309.api.app import create_app  # noqa: PLC0415

    logging.basicConfig(format="{message}", style="{", level=logging.ERROR)
    app = create_app()
    schema = app.openapi()
    click.echo(json.dumps(schema, indent=2))
