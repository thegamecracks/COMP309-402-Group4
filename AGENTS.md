# COMP309 Group Project — TPS crime classifier

COMP309 (Data Warehousing and Analytics), section 402, group 4: five students, one week, a
classifier over a Toronto Police Service open dataset served from a Flask API. The dataset is
**Traffic Collisions (ASR-T-TBL-001)** with a vulnerable-road-user label, fixed by
`docs/adr/0001-dataset-selection.md`.

Two console scripts do the work: `uv run comp309-predictor` (the pipeline) and `uv run comp309-api`
(the Flask server). Run every command from the repository root — artifact paths are relative to it
— and read `docs/build/layout.md` for the package map, the other commands, and where each artifact
lands.

## Where to look

| When you are…                                                                           | Read                                                                                |
| --------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| starting or picking up a task — its gate, and that gate's exit criteria                 | `docs/schedule.md`                                                                  |
| checking what's graded, or a course rule                                                | `docs/brief/assignment.md`                                                          |
| framing the problem, or citing an assumption (A#) or constraint (C#)                    | `docs/brief/scope.md`                                                               |
| reading the schema, label rule, or feature set — fixed, not re-derived from `data/raw/` | `docs/data/dataset.md`                                                              |
| checking what the clean stage dropped, or citing a cleaning count                       | `docs/data/cleaning.md`                                                             |
| exploring the data, or adding a figure or statistic                                     | `docs/data/exploration.md`                                                          |
| adding, reordering, or debugging a pipeline stage                                       | `docs/build/pipeline.md`                                                            |
| changing the API, the client, or the demo path                                          | `docs/build/api.md`                                                                 |
| preparing the archive, the demo run sheet, or an iteration answer                       | `docs/submission.md`                                                                |
| drafting the data-exploration answer an iteration probes                                | `docs/report/section-3-data-exploration.md`                                         |
| reviewing a change — the conventions it must satisfy                                    | `docs/build/pipeline.md` §Conventions, `docs/build/layout.md`, `docs/submission.md` |
| reopening a settled decision                                                            | `docs/adr/`                                                                         |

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
- A task is done when `prek run --all-files` and `uv run pytest` pass. Prek runs the rest — ruff
  check and format, ty, Biome, lychee, and the frontend's own check, lint, typecheck, and test
  hooks — so the hook configs are the list of gates and this file does not repeat them. Biome is
  the only hook that reads Markdown, so a docs-only change still has to pass it.
