# comp309-api

The FastAPI app that serves predictions from the `comp309-predictor` model bundles.

## Setup

```sh
uv run comp309-api
```

Run it from the repository root: the app loads `models/manifest.json` and the bundles beside it
from there, and `GET /` serves the client built into
`src/comp309/api/frontend/` by `bun run --filter comp309-frontend build`. When that build is
missing, the app logs a warning and serves the API routes only. It binds uvicorn's default
`127.0.0.1:8000`, which is also where the client's dev server expects it; `GET /api/docs` and
`GET /api/openapi.json` describe the
same endpoints as `docs/build/api.md`, which is the written contract.

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
