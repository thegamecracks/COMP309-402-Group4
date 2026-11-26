# comp309-api

The package for hosting the prediction API using the comp309-predictor package.

## Setup

```sh
uv run comp309-api
```

Run it from the repository root: the app loads `models/best.pkl` from there, and `GET /` serves
the client built from `packages/frontend/`. `docs/build/api.md` has the endpoints and the demo
path.

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
