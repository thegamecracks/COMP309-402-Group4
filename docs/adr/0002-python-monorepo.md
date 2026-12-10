# Python monorepo with uv workspaces

**Status: accepted 2026-11-26.** The framework named below changed to FastAPI under
[ADR 0005](0005-fastapi-instead-of-flask.md); the layout decision stands.

The pipeline and the API app have almost disjoint dependencies — pandas, scikit-learn, seaborn
and matplotlib against FastAPI, pydantic and uvicorn — and the client is a third toolchain. We keep one repository, one
`uv.lock` and one `.venv` for the Python code by making `packages/predictor` and `packages/api`
members of a uv workspace, and keep the Bun client outside the workspace because uv has no opinion
about it. `docs/build/layout.md` carries the resulting map.

## Decision

- The root `pyproject.toml` is the workspace, `comp309`. It ships no code; its only dependencies
  are the two members, so a single `uv sync` installs both.
- `packages/predictor` is the distribution `comp309-predictor`, import `comp309.predictor`. It owns
  `data/raw/` through the pipeline stages and writes `data/processed/`, `models/` and `figures/`.
- `packages/api` is the distribution `comp309-api`, import `comp309.api`. It holds the FastAPI app,
  its console script, and the route that serves the built client.
- `comp309` is a namespace package: neither member ships `comp309/__init__.py`, so the two
  distributions share one import root without one owning the other.
- `packages/frontend` is excluded from the uv workspace and managed by Bun. Since 2026-12-06 it is
  a member of a root Bun workspace (`package.json`, `bun.lock`, `biome.json`), so "the workspace"
  here always means the uv one.
- Each member ships a console script (`comp309-predictor`, `comp309-api`). There is no root
  `main.py`; `docs/build/pipeline.md` and `docs/build/api.md` name the entry points.
- Artifact directories stay at the repository root and are addressed relative to the working
  directory, so every stage and the API run from the root.

## Considered options

| Option                                            | Why not                                                                                                                                                                               |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One flat package with `src/steps/` and `src/api/` | The two halves would share a dependency list, so the deployed API would install matplotlib and seaborn, and nothing in the tree would say which half needs the web framework.         |
| Two repositories                                  | The demo is one clean checkout (C4); a second repository adds a clone step and a version pairing to keep in sync by hand.                                                             |
| One distribution with optional extras             | Still one installable, so the deployment story becomes "the same package with different extras" — harder to explain than two named services, and the graded item is the API alone.    |
| Artifacts inside `packages/predictor/`            | The API would reach into another distribution's directory for `models/best.pkl`. Root paths keep the seam at file level, at the cost of requiring every command to run from the root. |

## Consequences

- Three names per package — directory, distribution, import — so `docs/build/layout.md` holds the
  table and the member READMEs say which folder to open when a language server misreads the
  workspace.
- `uv add` must name the member (`--package <member>`, or run inside its directory). A bare
  `uv add` at the root lands in `comp309`, which ships no code.
- Artifact paths resolve against the working directory, so a stage started from inside a member
  writes elsewhere instead of failing. `pipeline.md` states running from the root as a rule.
- The docs' architecture description names uv workspaces and shows three packages rather than one
  `src/` tree (`docs/build/layout.md`).
- Two workspaces now sit at the root, one per language: `uv` owns the Python packages and `bun`
  owns the client and the repository-wide Biome formatting. The separation this ADR asks for is
  intact — neither tool installs the other's packages — but a reader has to know which workspace a
  command belongs to.
