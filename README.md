# COMP309-402-Group4

Data Analytics Group 4 Project, using the [Toronto Police Service](https://data.tps.ca/pages/open-data)
datasets.

![Frontend](docs/images/frontend.jpg)

## Installation

[uv](https://docs.astral.sh/uv/) is required. That's it! uv will setup your
Python installation and virtual environment as soon as you run one of the
entry points below:

```sh
uv run comp309-api        # Host API
uv run comp309-predictor  # Run model pipeline
```

Except for the JS frontend, you'll need [Bun](https://bun.sh/) too.
See the [readme](packages/frontend/README.md) there.

Models are pre-generated. To run the application with the frontend served
from the API itself, you can build it ahead of time:

```sh
bun install
bun run --filter comp309-frontend build
uv run comp309-api
```

## Layout

| Path                           | What it is          | Run with                                |
| ------------------------------ | ------------------- | --------------------------------------- |
| `packages/predictor/`          | Model pipeline      | `uv run comp309-predictor`              |
| `packages/api/`                | FastAPI             | `uv run comp309-api`                    |
| `packages/frontend/`           | JavaScript frontend | `bun run --filter comp309-frontend dev` |
| `data/`, `models/`, `figures/` | Data artifacts      | —                                       |
