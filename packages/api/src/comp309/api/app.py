"""Build the ASGI application and mount its domain routers."""

import importlib.metadata
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from comp309.api.routers import decisions, metrics, models, nodes, rows
from comp309.lib.logging import setup_logging
from comp309.predictor.artifacts import MODELS_DIR
from comp309.predictor.serving import load_registry
from fastapi import APIRouter, FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

__all__ = ("app", "create_app")

log = logging.getLogger(__name__)

_frontend_dir = Path(__file__).parent / "frontend"


def app() -> FastAPI:
    """Create the app with logging configured for uvicorn."""
    setup_logging(root_level=logging.INFO, project_level=logging.DEBUG)

    return create_app()


def create_app(models_dir: Path = MODELS_DIR) -> FastAPI:
    """Create the ASGI application.

    :param models_dir: The directory holding the manifest and the bundles it names.
    :returns: The configured FastAPI application.
    """
    assert __package__ is not None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        # Loaded once here rather than per request: unpickling 17 bundles takes about a
        # second, and a request must not pay it. ``load_registry`` returns ``None`` for an
        # unbuilt checkout, which the routes report as 503 rather than crashing on.
        app.state.registry = load_registry(models_dir)
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="COMP309",
        description="",
        version=importlib.metadata.version(__package__),
        dependencies=[],
        debug=False,
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )
    app.include_router(_make_api_router(), prefix="/api")

    if (_frontend_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
    else:
        log.warning(
            "Frontend not built! Run `bun run --filter comp309-frontend build` from repo root.",
        )

    # Middleware in LIFO order; bottom/outermost middleware runs first
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:3000", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(GZipMiddleware, compresslevel=1)
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts=["127.0.0.1"])
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost"],
    )

    return app


def _make_api_router() -> APIRouter:
    """Mount every domain router under its API prefix."""
    api = APIRouter()
    api.include_router(decisions.router, prefix="/decisions")
    api.include_router(metrics.router)
    api.include_router(models.router, prefix="/models")
    api.include_router(nodes.router, prefix="/nodes")
    api.include_router(rows.router, prefix="/test-rows")
    return api
