# comp309-api

The FastAPI app that serves predictions from the `comp309-predictor` model bundles.

## Setup

```sh
uv run comp309-api
```

You should run this from the repository root. The app loads `models/manifest.json`
and the bundles beside it from there.

If you have the frontend installed, you can also host the frontend from this API
by running `bun run --filter comp309-frontend build`, which builds the frontend
into `src/comp309/api/frontend/`. For development, you can just run the API
and `bun dev` servers together.

## Development

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
