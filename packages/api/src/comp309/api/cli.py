"""The ``comp309-api`` entry point: serve the FastAPI app the client posts to."""

import json
import logging

import click
from fastapi_cli.cli import main as fastapi_main


@click.group()
def main() -> None:
    """Start and manage the prediction API."""


@main.command(
    add_help_option=False,
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
def dev() -> None:
    """Run the `fastapi dev` command."""
    fastapi_main()


@main.command(
    add_help_option=False,
    context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
)
def run() -> None:
    """Run the `fastapi run` command."""
    fastapi_main()


@main.command()
def openapi() -> None:
    """Print the current OpenAPI schema in JSON format."""
    from comp309.api.app import create_app  # noqa: PLC0415

    logging.basicConfig(format="{message}", style="{", level=logging.ERROR)
    app = create_app()
    schema = app.openapi()
    click.echo(json.dumps(schema, indent=2))
