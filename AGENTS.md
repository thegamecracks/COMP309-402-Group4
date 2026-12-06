# COMP309 Group Project — TPS crime classifier

COMP309 (Data Warehousing and Analytics), section 402, group 4. Five students, one week:
train a classifier over a Toronto Police Service open dataset and serve it from a Flask
API. Grading is by iterations on 2026-12-03 (completed), 2026-12-08, and 2026-12-10; a class demo
on 2026-12-17 is ungraded.

The dataset is **Traffic Collisions (ASR-T-TBL-001)** with a vulnerable-road-user label, accepted
2026-11-25 — see `docs/adr/0001-dataset-selection.md`. The schema, label rule, and feature set
are fixed in `docs/data/dataset.md`; read them there rather than re-deriving them from the file.

## Layout

`packages/predictor` (`comp309-predictor`, import `comp309.predictor`) holds every pipeline
stage; `packages/api` (`comp309-api`, import `comp309.api`) holds the Flask app; both are members
of one uv workspace. `packages/frontend` is a member of a Bun workspace rooted at the repository
root, and the uv workspace excludes it. Directory, distribution and import names differ —
`docs/build/layout.md` has the map, the commands, and where artifacts land.

## Commands

Run from the repository root; artifact paths are relative to it.

- `uv run comp309-predictor` — the pipeline CLI.
- `uv run comp309-api` — the Flask server.
- `uv add --package <member> <pkg>` — change one member's dependencies.
- `bun install` — the client's dependencies, once, from the root.
- `bun run --filter comp309-frontend dev` — the client's dev server.
- `bun run check` / `bun run format` — Biome over the whole repository, Markdown included.
- `uv run python scripts/verify_adr_0001.py` — re-derives every figure in ADR 0001 from
  `data/raw/` and fails if the prose has gone stale.

The `pyproject.toml` files and `uv.lock` are the source of truth for the Python environment, and
the root `package.json`, `biome.json` and `bun.lock` are the same for the JS side — read them
rather than a list kept here.

## Docs

| When you are…                                           | Read                       |
| ------------------------------------------------------- | -------------------------- |
| checking what's graded, submitting, or a course rule    | `docs/brief/assignment.md` |
| framing the problem or citing an assumption             | `docs/brief/scope.md`      |
| picking the next milestone                              | `docs/schedule.md`         |
| loading, cleaning, or deriving features                 | `docs/data/dataset.md`     |
| finding a package, a command, or where an artifact goes | `docs/build/layout.md`     |
| adding or reordering a pipeline stage                   | `docs/build/pipeline.md`   |
| building the API, client, or demo                       | `docs/build/api.md`        |
| preparing the demo, the archive, or an iteration answer | `docs/submission.md`       |
| reopening a settled decision                            | `docs/adr/`                |

Task ownership and status live in GitHub issues, not in these docs.

## Rules that hold on every task

- Numbers and figures shown at an iteration come from a committed script; a hand-typed number is
  a bug.
- `data/raw/` is a read-only snapshot; transformations write to `data/processed/`.
- Locations are offset to road-intersection nodes, so no output, comment, or iteration answer
  claims address-level or individual-level detail (constraint C1 in `docs/brief/scope.md`).
- Before a task is done, all five gates pass: `uv run ruff check`, `uv run ruff format`,
  `uv run ty check`, `uv run pytest`, `bun run check`. Biome is the only gate that reads Markdown,
  so a docs-only change still has to pass it.
