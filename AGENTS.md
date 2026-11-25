# COMP309 Group Project — TPS crime classifier

COMP309 (Data Warehousing and Analytics), section 402, group 4. Five students, one week:
train a classifier over a Toronto Police Service open dataset and serve it from a Flask
API. Presentation is 2026-12-03 and includes live code execution.

The dataset is **Traffic Collisions (ASR-T-TBL-001)** with a vulnerable-road-user label, accepted
2026-11-25 — see `docs/adr/0001-dataset-selection.md`. The schema, label rule, and feature set
are fixed in `docs/data/dataset.md`; read them there rather than re-deriving them from the file.

## Commands

`uv run <command>` for everything; `uv add <pkg>` to change dependencies. `pyproject.toml`
and `uv.lock` are the source of truth for the environment — read them rather than a list
kept here. `main.py` is the current entry point. `uv run python scripts/verify_adr_0001.py`
re-derives every figure in ADR 0001 from `data/raw/` and fails if the prose has gone stale.

## Docs

| When you are… | Read |
| --- | --- |
| checking what's graded, submitting, or a course rule | `docs/brief/assignment.md` |
| framing the problem or citing an assumption | `docs/brief/scope.md` |
| picking the next milestone | `docs/schedule.md` |
| loading, cleaning, or deriving features | `docs/data/dataset.md` |
| adding or reordering a pipeline stage | `docs/build/pipeline.md` |
| building the API, client, or demo | `docs/build/api.md` |
| drafting slides or the demo script | `docs/presentation.md` |
| reopening a settled decision | `docs/adr/` |

Task ownership and status live in GitHub issues, not in these docs.

## Rules that hold on every task

- Numbers and figures in the deck come from a committed script; a hand-typed number is a bug.
- `data/raw/` is a read-only snapshot; transformations write to `data/processed/`.
- Locations are offset to road-intersection nodes, so no output, comment, or slide claims
  address-level or individual-level detail (constraint C1 in `docs/brief/scope.md`).
