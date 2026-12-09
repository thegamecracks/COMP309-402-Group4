"""The ``comp309-api`` entry point: serve the FastAPI app the client posts to."""

import json
import logging

import click


@click.group(invoke_without_command=True)
def main() -> None:
    """Start and manage the prediction API."""
    import uvicorn  # noqa: PLC0415

    uvicorn.run(
        "comp309.api.app:app",
        factory=True,
        port=5000,
        reload=True,
    )


@main.command()
def openapi() -> None:
    """Print the current OpenAPI schema in JSON format."""
    from comp309.api.app import create_app  # noqa: PLC0415

    logging.basicConfig(format="{message}", style="{", level=logging.ERROR)
    app = create_app()
    schema = app.openapi()
    click.echo(json.dumps(schema, indent=2))
