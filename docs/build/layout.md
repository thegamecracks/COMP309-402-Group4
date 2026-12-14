# Repository layout

One uv workspace holds the Python packages and one Bun workspace holds the client; each excludes
the other's packages, so `uv sync` and `bun install` never install into each other. Run commands
from the repository root, because artifacts are addressed relative to it.

## Packages

| Directory             | Distribution        | Import name         | Owns                                                              |
| --------------------- | ------------------- | ------------------- | ----------------------------------------------------------------- |
| `packages/predictor/` | `comp309-predictor` | `comp309.predictor` | `data/raw/` → stages → `data/processed/`, `models/`, `figures/`   |
| `packages/api/`       | `comp309-api`       | `comp309.api`       | the FastAPI app, its routes, and serving the built client         |
| `packages/lib/`       | `comp309-lib`       | `comp309.lib`       | logging setup and the console both Python packages report through |
| `packages/frontend/`  | `comp309-frontend`  | —                   | the Solid client, described in `packages/frontend/README.md`      |

Three names, one package: the directory says `predictor`, uv installs `comp309-predictor`, and
Python imports `comp309.predictor`. `comp309-frontend` is the client's Bun workspace name — the
name `bun run --filter` matches — not a Python distribution. `comp309` is a namespace package split
across all three Python distributions — there is no `comp309/__init__.py`, and adding one would
hide the others.

`comp309-lib` holds what both other packages need and neither owns: `setup_logging`, the console
that human-facing output goes through, and the `rich` dependency behind them. The predictor's CLI
and the API's entry point both call it, so it sits below both rather than inside either.

Every module in `comp309.predictor` and `comp309.api` declares `__all__`. Functions, classes, and
type aliases are public; constants are public only in the modules whose purpose is to state a fact
(`artifacts`, `columns`, `execution`, `label`, `transformers`), because a stage's interface is
its `run` and its tunables are not. The declaration is documentation rather than enforcement: no
test checks that it is complete, so adding a public name is a reviewable omission.

The root `pyproject.toml` is the workspace: `comp309` holds no code and depends only on the
predictor and the API, so one `uv sync` at the root installs all three members into one `.venv`
behind one `uv.lock`. `comp309-lib` arrives through both of them rather than being declared by the
root. The API depends on the predictor package, so the artifact's class — and the validation data it
carries — comes from the package that trained the model.

## Commands

| Task                             | Command                                                           |
| -------------------------------- | ----------------------------------------------------------------- |
| install every Python package     | `uv sync`                                                         |
| run the pipeline                 | `uv run comp309-predictor`                                        |
| serve the app                    | `uv run comp309-api`                                              |
| print the OpenAPI document       | `uv run comp309-api openapi`                                      |
| add a dependency                 | `uv add --package comp309-predictor <pkg>`                        |
| run the Python tests             | `uv run pytest`                                                   |
| install the client               | `bun install`                                                     |
| run the client's dev server      | `bun run --filter comp309-frontend dev`                           |
| build the client bundle          | `bun run --filter comp309-frontend build`                         |
| regenerate the client            | `bun run --filter comp309-frontend orval:generate`                |
| rebuild the vendored Orval       | `bun run --filter comp309-frontend orval:vendor`                  |
| test, lint, typecheck the client | `bun run --filter comp309-frontend test`, `… lint`, `… typecheck` |
| lint and format the repo         | `bun run check`, `bun run format`                                 |
| run every gate                   | `prek run --all-files`                                            |

`uv run` from a member directory resolves to the same workspace `.venv`, but the artifact paths
below are relative to the root, so a stage started inside a member writes its output somewhere
else. Run from the root. `bun run --filter <name> <script>` runs one workspace member's script
from the root too; the filter matches the package name (`comp309-frontend`), not the directory.
`prek run --all-files` is the gate list (`.pre-commit-config.yaml`). It also runs the client's own
hooks from `packages/frontend/`, whose nested config adds `bun install`, `lint`, `typecheck`, and
`test` to the root's formatter and link check.

## Artifacts

| Path              | Tracked                                                              | Written by              |
| ----------------- | -------------------------------------------------------------------- | ----------------------- |
| `data/raw/`       | yes — read-only snapshot                                             | `../data/dataset.md` §1 |
| `data/processed/` | no                                                                   | stages 2–4              |
| `models/`         | yes — while the archive fits Luminate's cap (C4, `../submission.md`) | stages 5–6              |
| `figures/`        | no                                                                   | stages 1 and 6          |

`pipeline.md` owns the stage contract; this table only says which of its paths git tracks. Ignored
artifacts are rebuilt by re-running the stage that writes them (C5). `data/processed/clean.*` and
`features.*` are inspection snapshots for exploration and the iteration evidence; `train.*` and
`test.*` are the locked split and `split_stats.json` records its counts. Stages 5–6 read only
`train.*` and `test.*` (`pipeline.md`). `models/` holds one bundle per candidate, plus
`metrics.json`, `comparison.md`, `manifest.json`, `evaluation.json`, and `test-rows.json`.

## notebooks/

Tracked, and part of the submission (`../submission.md`). The exploration notebook is the working
record behind `docs/data/exploration.md`, and its output is what carries exploratory figures into
the submission, because `figures/` is ignored. A notebook is never the home of a transform or a
model: the pipeline rules in `pipeline.md` still apply.

## scripts/

Standalone entry points that belong to no package, run as `uv run python scripts/<name>.py`.
`scripts/verify_adr_0001.py` and `scripts/verify_adr_0003.py` are the C5 guards: each re-derives
its ADR's figures from `data/raw/` and fails when the prose goes stale.
`scripts/measure_snap_threshold.py` is not a guard: it reproduces the map snap threshold table in
`../build/modeling.md` §Map snap threshold from `data/processed/train.*`, so it runs after stage 4
and prints the spacing its choice is measured against. Ruff's per-file ignores treat `scripts/` as
scripts rather than as a package.

## Frontend

The root `package.json` is the Bun workspace. It lists `packages/*` as workspaces and carries the
`check` and `format` scripts, so one `bun install` at the root installs every member's
dependencies, all resolved from the one root `bun.lock`; `pyproject.toml` still excludes
`packages/frontend`, so the Python workspace ignores it. Bun tooling therefore installs once for
the whole repository rather than once per member, and a lockfile inside a member is never read.

The root `biome.json` is the only Biome config in the tree, and it covers the whole repository:
the client's JS, TS, CSS and JSON, plus the Markdown and YAML of `docs/` and the package READMEs.
That is why a docs edit has to pass `bun run check` — Biome is the formatter those files obey.
It reads `.gitignore`, so bundles and `node_modules` stay out of the run.

`packages/frontend` keeps what is its own: `package.json` (its scripts and dependencies),
`AGENTS.md`, `README.md`, the tool configs (`rsbuild.config.ts`, `rstest.config.ts`,
`rslint.config.ts`, `tsconfig.json`), `.agents/skills/` with the `skills-lock.json` that pins it,
and a `.pre-commit-config.yaml`. Prek discovers that nested config as a project of its own and
runs its hooks from this directory, so they call the package's `check`, `lint` and `test` rather
than the root's. It has no lockfile, `biome.json` or `.gitignore` of its own, because those live at
the root. `bun run --filter comp309-frontend build` writes the bundle into
`packages/api/src/comp309/api/frontend/`, which the API serves at `GET /` (`api.md`); the build is
ignored by git and rebuilt on demand.

## Generated client

`packages/frontend/src/api/` is generated output, not source: `orval.config.ts` and the OpenAPI
document `bun run --filter comp309-frontend orval:generate` writes to
`packages/frontend/openapi.json` describe the app's routes, and the same command rewrites the hooks
and the models beside them (`api.md` §Client). The document is written by the API itself, so a route
or envelope change is made in `packages/api/`, regenerated, and committed as the client that
consumes it; the document is a build artifact and git ignores it. `orval:vendor` rebuilds
`vendored/` from a pinned Orval checkout; `packages/frontend/vendored/README.md` owns the provenance
and the rebuild steps.
