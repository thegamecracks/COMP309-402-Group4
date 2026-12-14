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

## Network behaviour

uvicorn binds its default `127.0.0.1:8000`, and the app answers only requests whose `Host` header
is `127.0.0.1` or `localhost`. Anything else is a `400 Invalid host header` from
`TrustedHostMiddleware`, so reach the app at `http://localhost:8000` or `http://127.0.0.1:8000`,
not at a LAN address, a container hostname, or a forwarded domain.

The remaining middleware is narrow for the same reason. `CORSMiddleware` allows only the client's
dev server origins (`http://localhost:3000` and `http://127.0.0.1:3000`), `GZipMiddleware`
compresses responses at level 1, and `ProxyHeadersMiddleware` trusts proxy headers from
`127.0.0.1` only. All four are installed in `src/comp309/api/app.py`.

## Development

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
