# COMP309-402-Group4

Data Analytics Group 4 Project, using the [Toronto Police Service](https://data.tps.ca/pages/open-data)
datasets.

![Frontend](docs/images/frontend.jpg)

## What is expected

A classifier over a TPS dataset, served by a FastAPI app and exercised from a client against rows the
model never saw. Grading is by iterations on measured progress, not by a written report: each
iteration asks the group to explain six topics — executive summary, overview of the solution, data
exploration, feature selection, data modelling, model building — from the docs and the artifacts
the iteration runs.

- What is graded, and the submission mechanics: [`docs/brief/assignment.md`](docs/brief/assignment.md)
- The gates and the date each one is looked at: [`docs/schedule.md`](docs/schedule.md)
- Which doc answers which topic, and how the archive is built: [`docs/submission.md`](docs/submission.md)

Task ownership and status live in the issue board, not in these docs.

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

The client's API bindings are generated rather than written: `bun run --filter comp309-frontend
orval:generate` reads the app's OpenAPI document into `packages/frontend/openapi.json` and rewrites
`packages/frontend/src/api/`, both of which are committed. A route change is made in
`packages/api/` and regenerated, not edited in the client. See
[`docs/build/api.md`](docs/build/api.md) §Client.

## Layout

| Path                           | What it is          | Run with                                |
| ------------------------------ | ------------------- | --------------------------------------- |
| `packages/predictor/`          | Model pipeline      | `uv run comp309-predictor`              |
| `packages/api/`                | FastAPI             | `uv run comp309-api`                    |
| `packages/frontend/`           | JavaScript frontend | `bun run --filter comp309-frontend dev` |
| `data/`, `models/`, `figures/` | Data artifacts      | —                                       |

## Task map

```mermaid
flowchart TD
  subgraph G0["G0 · repo ready"]
    i01["#1 · Pin Python version and add matplotlib"]
    i02["#2 · Review candidate datasets against ADR 0001's criteria"]
    i03["#3 · File and label this issue set"]
  end

  subgraph G1["G1 · dataset locked"]
    i04{"#4 · Select dataset and agree on classification labels"}
    i05["#5 · Add dataset file and metadata"]
    i06["#6 · Document schema table, label derivation, and class balance"]
    i07["#7 · Scaffold data processing pipeline"]
    i24{"#24 · Ask about submission requirements (report vs. presentation, filename)"}
    i30{"#30 · Record iteration grading, the archive submission, and the ungraded demo"}
  end

  subgraph G2["G2 · exploration done"]
    i08["#8 · Explore dataset for correlations"]
    i09["#9 · Write script to clean dataset"]
    i10{"#10 · Decide encoding, imbalance, and the client's snap radius"}
  end

  subgraph G3["G3 · model chosen"]
    i12["#12 · Create model features"]
    i13["#13 · Split data into training and testing sets"]
    i14["#14 · Train logistic regression and decision tree models"]
    i15["#15 · Score and evaluate models"]
    i16{"#16 · Choose best fitting model from evaluation"}
    i18["#18 · (Optional) Add fancy features like models and visualizations"]
  end

  subgraph G4["G4 · deployment working"]
    i19["#19 · Create Flask API to run model predictions"]
    i20{"#20 · Choose frontend client to demonstrate API"}
    i21["#21 · Build frontend client and try predictions from test set"]
    i22["#22 · Validate against the bundle and score held-out rows"]
    i23["#23 · Update api.md with final architecture"]
  end

  subgraph G5["G5 · rehearsal"]
    i26["#26 · Rehearse the clean checkout, the demo, and the archive"]
    i27["#27 · Submit git archive main to Luminate"]
  end

  subgraph G6["G6 · demo and submission"]
    i28["#28 · Demo the project to the class on 2026-12-17"]
  end

  i02 --> i04
  i04 --> i05
  i04 --> i24
  i05 --> i06
  i05 --> i08
  i06 --> i09
  i07 --> i08
  i07 --> i09
  i08 --> i10
  i09 --> i10
  i10 --> i12
  i12 --> i13
  i12 --> i19
  i13 --> i14
  i14 --> i15
  i15 --> i16
  i15 --> i18
  i15 --> i19
  i19 --> i20
  i19 --> i22
  i19 --> i23
  i20 --> i21
  i21 --> i26
  i22 --> i23
  i23 --> i26
  i24 --> i30
  i30 --> i27
  i26 --> i27
  i27 --> i28

  classDef decision fill:#fdf0d5,stroke:#b8860b,stroke-width:2px,color:#000
  classDef optional fill:#f6f6f6,stroke:#888,stroke-dasharray:5 4,color:#444
  class i04,i10,i16,i20,i24,i30 decision
  class i18 optional

  click i01 "https://github.com/thegamecracks/COMP309-402-Group4/issues/1"
  click i02 "https://github.com/thegamecracks/COMP309-402-Group4/issues/2"
  click i03 "https://github.com/thegamecracks/COMP309-402-Group4/issues/3"
  click i04 "https://github.com/thegamecracks/COMP309-402-Group4/issues/4"
  click i05 "https://github.com/thegamecracks/COMP309-402-Group4/issues/5"
  click i06 "https://github.com/thegamecracks/COMP309-402-Group4/issues/6"
  click i07 "https://github.com/thegamecracks/COMP309-402-Group4/issues/7"
  click i08 "https://github.com/thegamecracks/COMP309-402-Group4/issues/8"
  click i09 "https://github.com/thegamecracks/COMP309-402-Group4/issues/9"
  click i10 "https://github.com/thegamecracks/COMP309-402-Group4/issues/10"
  click i12 "https://github.com/thegamecracks/COMP309-402-Group4/issues/12"
  click i13 "https://github.com/thegamecracks/COMP309-402-Group4/issues/13"
  click i14 "https://github.com/thegamecracks/COMP309-402-Group4/issues/14"
  click i15 "https://github.com/thegamecracks/COMP309-402-Group4/issues/15"
  click i16 "https://github.com/thegamecracks/COMP309-402-Group4/issues/16"
  click i18 "https://github.com/thegamecracks/COMP309-402-Group4/issues/18"
  click i19 "https://github.com/thegamecracks/COMP309-402-Group4/issues/19"
  click i20 "https://github.com/thegamecracks/COMP309-402-Group4/issues/20"
  click i21 "https://github.com/thegamecracks/COMP309-402-Group4/issues/21"
  click i22 "https://github.com/thegamecracks/COMP309-402-Group4/issues/22"
  click i23 "https://github.com/thegamecracks/COMP309-402-Group4/issues/23"
  click i24 "https://github.com/thegamecracks/COMP309-402-Group4/issues/24"
  click i26 "https://github.com/thegamecracks/COMP309-402-Group4/issues/26"
  click i27 "https://github.com/thegamecracks/COMP309-402-Group4/issues/27"
  click i28 "https://github.com/thegamecracks/COMP309-402-Group4/issues/28"
  click i30 "https://github.com/thegamecracks/COMP309-402-Group4/issues/30"
```
