# COMP309 Group Project — TPS crime classifier

COMP309 (Data Warehousing and Analytics), section 402, group 4: five students, one week, a
classifier over a Toronto Police Service open dataset served from a FastAPI app. The dataset is
**Traffic Collisions (ASR-T-TBL-001)** with a vulnerable-road-user label, fixed by
`docs/adr/0001-dataset-selection.md`. The stratified split is fixed by
`docs/adr/0004-stratified-split-and-model-matrix.md` and the candidate matrix by
`docs/adr/0008-balance-tiers-instead-of-a-weights-axis.md`.

Two console scripts do the work: `uv run comp309-predictor` (the pipeline) and `uv run comp309-api`
(the FastAPI server). Run every command from the repository root — artifact paths are relative to it
— and read `docs/build/layout.md` for the package map, the other commands, and where each artifact
lands.

## Where to look

- **Starting or picking up a task** — its gate, and that gate's exit criteria
  `docs/schedule.md`
- **Checking what's graded** — or a course rule
  `docs/brief/assignment.md`
- **Framing the problem** — or citing an assumption (A#) or constraint (C#)
  `docs/brief/scope.md`
- **Reading the schema, label rule, feature set, or split** — fixed, not re-derived from `data/raw/`
  `docs/data/dataset.md`
- **Checking what the clean stage dropped** — or citing a cleaning count
  `docs/data/cleaning.md`
- **Exploring the data** — or adding a figure or statistic
  `docs/data/exploration.md`
- **Adding, reordering, or debugging a pipeline stage**
  `docs/build/pipeline.md`
- **Choosing a feature's encoding, the balancing matrix, or the snap threshold**
  `docs/build/modeling.md`
- **Changing the API, the frontend, or the demo path**
  `docs/build/api.md`
- **Writing, testing, or debugging the frontend** — its commands, Solid 2.0 rules, library docs, and
  skills
  `packages/frontend/AGENTS.md`
- **Preparing the archive, the demo run sheet, or an iteration answer**
  `docs/submission.md`
- **Drafting the data-exploration answer an iteration probes**
  `docs/report/section-3-data-exploration.md`
- **Reviewing a change** — the conventions it must satisfy
  `docs/build/pipeline.md` §Conventions, `docs/build/layout.md`, `docs/submission.md`
- **Reopening a settled decision**
  `docs/adr/`

Task ownership and status live in GitHub issues, not in these docs.

## Required tools

| Tool     | Installation                                            |
| -------- | ------------------------------------------------------- |
| `bun`    | https://bun.com/docs/installation                       |
| `git`    | https://git-scm.com/install/                            |
| `lychee` | https://lychee.cli.rs/guides/getting-started/           |
| `prek`   | https://prek.j178.dev/installation/                     |
| `uv`     | https://docs.astral.sh/uv/getting-started/installation/ |

If any of them is missing, **stop what you are doing and block**: do not start the task, do not
work around the missing tool, and do not install it yourself. Tell your user which tools are
missing, give the link from the table, and wait for them to install it and confirm. Check with
their `--version` flags.

Everything else — ruff, ty, pytest, Biome, Rslint, Rstest, Rsbuild, TypeScript — comes from
`uv sync` and `bun install` behind the lockfiles.

## Rules that hold on every task

- Numbers shown at an iteration come from a committed script (C5); a hand-typed number is a bug.
- `data/raw/` is a read-only snapshot; transformations write to `data/processed/`.
- Locations are offset to road-intersection nodes, so no output, comment, or iteration answer
  claims address-level or individual-level detail (C1).
- A task is done when `prek run --all-files` pass. If a task changes Python code,
  `uv run pytest -q --tb=short -m "slow or not slow"` must also pass: the default run skips
  `slow` tests, which read the committed snapshot end to end. Add `-n0` when iterating on one
  test module, where xdist's worker startup costs more than it saves. After running pytest, view
  missed code coverage with `uv run coverage report --skip-covered --skip-empty --show-missing`.
