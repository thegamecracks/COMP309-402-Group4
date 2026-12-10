"""The ``comp309-api`` entry point: serve the FastAPI app the client posts to."""

import json
import logging
from pathlib import Path

import click
from click import Context

_api_dir = Path(__file__).parent.parent.parent.parent  # packages/api/
_packages_dir = _api_dir.parent
_lib_dir = _packages_dir / "lib"
_predictor_dir = _packages_dir / "predictor"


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
        reload_dirs=[str(_api_dir), str(_lib_dir), str(_predictor_dir)],
    )


@main.command()
def openapi() -> None:
    """Print the current OpenAPI schema in JSON format."""
    from comp309.api.app import create_app  # noqa: PLC0415

    logging.basicConfig(format="{message}", style="{", level=logging.ERROR)
    app = create_app()
    schema = app.openapi()
    click.echo(json.dumps(schema, indent=2))
