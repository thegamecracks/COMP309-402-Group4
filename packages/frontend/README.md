# Frontend

The client for the API, and the one part of the repository outside the uv workspace: `uv sync`
ignores this folder. It belongs to the root Bun workspace instead, so its dependencies and its
Biome config live at the repository root. `bun run --filter comp309-frontend build` writes the bundle into
`packages/api/src/comp309/api/frontend/`, which the FastAPI app serves at `GET /` (see
`docs/build/api.md`).

## Setup

Install [Bun](https://bun.sh/), then run these from the repository root:

```bash
bun install
# Build or run:
bun run --filter comp309-frontend dev
bun run --filter comp309-frontend build
bun run --filter comp309-frontend preview
# Tests:
bun run --filter comp309-frontend lint
bun run --filter comp309-frontend test
bun run --filter comp309-frontend typecheck
# Generated client:
bun run --filter comp309-frontend orval:generate
bun run --filter comp309-frontend orval:vendor
# Formatting, shared with the rest of the repository:
bun run check
bun run format
```

`check` and `format` are root scripts, so they cover the whole repository, this package included.
The same two scripts are also defined here for a frontend-only pass.

## Development

Run `uv run comp309-api` from the repository root beside `bun run --filter comp309-frontend dev`.
The dev server calls the API directly at `http://localhost:8000`, so its generated and hand-written
clients share one base URL and the bundle needs no URL config in production. Set `PUBLIC_API_URL`
to override either mode; the build defaults to relative paths because the FastAPI app serves the
bundle from its own origin (see `docs/build/api.md`).

Every call the client makes comes from the generated client in `src/api/`: Orval builds it from the
API's OpenAPI document, which `orval:generate` writes to `openapi.json` before regenerating the
hooks and models. That document is a build artifact and git ignores it; the generated files are
what the repository carries. Those files are generated, so a route or envelope change is made in
`packages/api/` and regenerated here rather than edited by hand. `src/lib/api.ts` keeps only the
unwrapping FastAPI's validation body needs.

## Vendored Orval

`orval` and its `@orval/*` packages are built from a pinned upstream commit and committed
under `vendored/`, because the published release still emits Solid 1.x = `mergeProps` imports.
See [`vendored/README.md`](vendored/README.md) for provenance and rebuild instructions.

## Resources

Project management tools:

| Name                   | Description                      |
| ---------------------- | -------------------------------- |
| [Bun](https://bun.sh/) | JS runtime and workspace manager |

Runtime dependencies:

| Name                                           | Description      |
| ---------------------------------------------- | ---------------- |
| [Solid 2.0](https://www.solidjs.com/)          | UI library       |
| [Leaflet](https://leafletjs.com/examples.html) | Interactive maps |

Development tools:

| Name                                          | Description                           |
| --------------------------------------------- | ------------------------------------- |
| [Biome](https://biomejs.dev/)                 | Formatter and linter (root workspace) |
| [Orval](https://orval.dev/)                   | OpenAPI client generator              |
| [Rsbuild](https://rsbuild.rs)                 | Build tool                            |
| [Rslint](https://rslint.rs/)                  | Linter                                |
| [Rstest](https://rstest.rs/)                  | Test framework                        |
| [TailwindCSS](https://tailwindcss.com/)       | CSS utility classes                   |
| [TypeScript](https://www.typescriptlang.org/) | Strict typing                         |
