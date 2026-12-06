# Repository layout

One uv workspace holds the Python packages; the frontend is a Bun project the workspace excludes.
Run commands from the repository root, because artifacts are addressed relative to it.

## Packages

| Directory             | Distribution        | Import name         | Owns                                                            |
| --------------------- | ------------------- | ------------------- | --------------------------------------------------------------- |
| `packages/predictor/` | `comp309-predictor` | `comp309.predictor` | `data/raw/` → stages → `data/processed/`, `models/`, `figures/` |
| `packages/api/`       | `comp309-api`       | `comp309.api`       | the Flask app, its routes, and serving the built client         |
| `packages/frontend/`  | — (Bun)             | —                   | the Solid client, described in `packages/frontend/README.md`    |

Three names, one package: the directory says `predictor`, uv installs `comp309-predictor`, and
Python imports `comp309.predictor`. `comp309` is a namespace package split across both Python
distributions — there is no `comp309/__init__.py`, and adding one would hide the other half.

The root `pyproject.toml` is the workspace: `comp309` holds no code and depends only on the two
members, so one `uv sync` at the root installs both into one `.venv` behind one `uv.lock`. The API
depends on the predictor package, so the artifact's class — and the validation data it carries —
comes from the package that trained the model.

## Commands

| Task                       | Command                                              |
| -------------------------- | ---------------------------------------------------- |
| install both packages      | `uv sync`                                            |
| run the pipeline           | `uv run comp309-predictor`                           |
| serve the app              | `uv run comp309-api`                                 |
| add a dependency           | `uv add --package comp309-predictor <pkg>`           |
| install and run the client | `cd packages/frontend && bun install && bun run dev` |

`uv run` from a member directory resolves to the same workspace `.venv`, but the artifact paths
below are relative to the root, so a stage started inside a member writes its output somewhere
else. Run from the root.

## Artifacts

| Path              | Tracked                                                              | Written by              |
| ----------------- | -------------------------------------------------------------------- | ----------------------- |
| `data/raw/`       | yes — read-only snapshot                                             | `../data/dataset.md` §1 |
| `data/processed/` | no                                                                   | stages 2–4              |
| `models/`         | yes — while the archive fits Luminate's cap (C4, `../submission.md`) | stages 5–6              |
| `figures/`        | no                                                                   | stages 1 and 6          |

`pipeline.md` owns the stage contract; this table only says which of its paths git tracks. Ignored
artifacts are rebuilt by re-running the stage that writes them (C5). `data/processed/clean.*` and
`features.*` are inspection snapshots for exploration and the iteration evidence; stages 5–6 read
only `train.*` and `test.*` (`pipeline.md`).

## notebooks/

Tracked, and part of the submission (`../submission.md`). The exploration notebook is the working
record behind `docs/data/exploration.md`, and its output is what carries exploratory figures into
the submission, because `figures/` is ignored. A notebook is never the home of a transform or a
model: the pipeline rules in `pipeline.md` still apply.

## scripts/

Standalone entry points that belong to no package, run as `uv run python scripts/<name>.py`.
`scripts/verify_adr_0001.py` is the C5 guard: it re-derives ADR 0001's figures from `data/raw/`
and fails when the prose goes stale. Ruff's per-file ignores treat `scripts/` as scripts rather
than as a package.

## Frontend

`packages/frontend` has its own `package.json`, lockfile, `AGENTS.md`, and pre-commit config, and
the workspace root excludes it. The toolchains stay separate: `uv` owns the Python packages, `bun`
owns the client. `bun run build` writes the bundle that the API serves at `GET /` (`api.md`).
