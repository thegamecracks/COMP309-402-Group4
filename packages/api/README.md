# comp309-api

The FastAPI app that serves predictions from the `comp309-predictor` model bundles.

## Setup

```sh
uv run comp309-api
```

Run it from the repository root: the app loads `models/manifest.json` and the bundles beside it
from there, and `GET /` serves the client built from `packages/frontend/`. It binds
`127.0.0.1:5000` so the client's dev proxy needs no override; `GET /docs` and `GET /openapi.json`
describe the same endpoints as `docs/build/api.md`, which is the written contract.

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
