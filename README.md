# COMP309-402-Group4

Group 4's project for COMP309 (Data Warehousing and Analytics), section 402: a classifier over a
[Toronto Police Service](https://www.tps.ca/data-maps/data-analytics/) open dataset, served from a
Flask API. Presented 2026-12-03.

**Status: in progress.** The dataset is not yet chosen — see
[`docs/adr/0001-dataset-selection.md`](docs/adr/0001-dataset-selection.md).

## Where to start

[`AGENTS.md`](AGENTS.md) indexes every document in `docs/` by the task it serves. Read
[`docs/brief/assignment.md`](docs/brief/assignment.md) for what the course grades and
[`docs/schedule.md`](docs/schedule.md) for the week's gates. Task ownership lives in GitHub issues.

## Installation

Python 3.11 or greater is required.

For a conventional [Python](https://www.python.org/downloads/) installation:

```sh
        $ python -m venv .venv
        $ source .venv/bin/activate  # Windows: .venv\Scripts\activate
(.venv) $ pip install .
(.venv) $ python main.py
...
```

If you use [uv](https://docs.astral.sh/uv/), simply use `uv run` and it will
automatically create a virtual environment for you:

```sh
uv run main.py
```

For Anaconda, I'm not sure about the installation instructions.
You may already have the necessary packages to run the scripts.
