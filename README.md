# COMP309-402-Group4

Group 4's project for COMP309 (Data Warehousing and Analytics), section 402: a classifier over a
[Toronto Police Service open dataset](https://data.tps.ca/pages/open-data), served from a Flask
API. Presented 2026-12-03.

**Status: in progress.** The dataset is not yet chosen — see
[`docs/adr/0001-dataset-selection.md`](docs/adr/0001-dataset-selection.md).

## Where to start

[`AGENTS.md`](AGENTS.md) indexes every document in `docs/` by the task it serves. Read
[`docs/brief/assignment.md`](docs/brief/assignment.md) for what the course grades and
[`docs/schedule.md`](docs/schedule.md) for the week's gates. Task ownership lives in GitHub issues.

## Task map

Every box is a GitHub issue, numbered as filed and linked to its issue. An edge points from a
blocker to the work it blocks, so a box is startable when everything above it is closed. Diamonds
are decisions; the dashed box is optional work and the first thing cut when a gate slips. The
clusters are the gates in [`docs/schedule.md`](docs/schedule.md) — that file owns the exit criteria,
and each issue body owns the detail.

```mermaid
flowchart TD
  subgraph G0["G0 · repo ready (Nov 24)"]
    i01["#1 · Pin Python version and add matplotlib"]
    i02["#2 · Review candidate datasets against ADR 0001's criteria"]
    i03["#3 · File and label this issue set"]
  end

  subgraph G1["G1 · dataset locked (Nov 26)"]
    i04{"#4 · Select dataset and agree on classification labels"}
    i05["#5 · Add dataset file and metadata"]
    i06["#6 · Document schema table, label derivation, and class balance"]
    i07["#7 · Scaffold data processing pipeline"]
    i24{"#24 · Ask about submission requirements (report vs. presentation, filename)"}
  end

  subgraph G2["G2 · exploration done (Nov 28)"]
    i08["#8 · Explore dataset for correlations"]
    i09["#9 · Write script to clean dataset"]
    i10{"#10 · Figure out model features, encoding, and imbalance"}
    i11["#11 · Deck sections 3–4: Data exploration and findings; Feature selection"]
  end

  subgraph G3["G3 · model chosen (Nov 30)"]
    i12["#12 · Create model features"]
    i13["#13 · Split data into training and testing sets"]
    i14["#14 · Train logistic regression and decision tree models"]
    i15["#15 · Score and evaluate models"]
    i16{"#16 · Choose best fitting model from evaluation"}
    i17["#17 · Deck sections 5–6: Data modelling; Model building"]
    i18["#18 · (Optional) Add fancy features like models and visualizations"]
  end

  subgraph G4["G4 · deployment working (Dec 1)"]
    i19["#19 · Create Flask API to run model predictions"]
    i20{"#20 · Choose frontend client to demonstrate API"}
    i21["#21 · Build frontend client and try predictions from test set"]
    i22["#22 · Validate against the feature spec and score held-out rows"]
    i23["#23 · Update api.md with final architecture"]
  end

  subgraph G5["G5 · rehearsal (Dec 2)"]
    i25["#25 · Deck sections 1–2: Executive summary; Overview of the solution"]
    i26["#26 · Dry run from a clean checkout with the network off, timed"]
    i27["#27 · Assemble and name the submission zip"]
  end

  subgraph G6["G6 · present and submit (Dec 3)"]
    i28["#28 · Present live and upload the zip"]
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
  i08 --> i11
  i09 --> i10
  i10 --> i11
  i10 --> i12
  i12 --> i13
  i12 --> i19
  i13 --> i14
  i14 --> i15
  i15 --> i16
  i15 --> i17
  i15 --> i18
  i15 --> i19
  i16 --> i17
  i19 --> i20
  i19 --> i22
  i19 --> i23
  i20 --> i21
  i21 --> i26
  i22 --> i23
  i22 --> i25
  i11 --> i25
  i17 --> i25
  i23 --> i26
  i24 --> i27
  i25 --> i26
  i26 --> i27
  i27 --> i28

  classDef decision fill:#fdf0d5,stroke:#b8860b,stroke-width:2px,color:#000
  classDef optional fill:#f6f6f6,stroke:#888,stroke-dasharray:5 4,color:#444
  class i04,i10,i16,i20,i24 decision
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
  click i11 "https://github.com/thegamecracks/COMP309-402-Group4/issues/11"
  click i12 "https://github.com/thegamecracks/COMP309-402-Group4/issues/12"
  click i13 "https://github.com/thegamecracks/COMP309-402-Group4/issues/13"
  click i14 "https://github.com/thegamecracks/COMP309-402-Group4/issues/14"
  click i15 "https://github.com/thegamecracks/COMP309-402-Group4/issues/15"
  click i16 "https://github.com/thegamecracks/COMP309-402-Group4/issues/16"
  click i17 "https://github.com/thegamecracks/COMP309-402-Group4/issues/17"
  click i18 "https://github.com/thegamecracks/COMP309-402-Group4/issues/18"
  click i19 "https://github.com/thegamecracks/COMP309-402-Group4/issues/19"
  click i20 "https://github.com/thegamecracks/COMP309-402-Group4/issues/20"
  click i21 "https://github.com/thegamecracks/COMP309-402-Group4/issues/21"
  click i22 "https://github.com/thegamecracks/COMP309-402-Group4/issues/22"
  click i23 "https://github.com/thegamecracks/COMP309-402-Group4/issues/23"
  click i24 "https://github.com/thegamecracks/COMP309-402-Group4/issues/24"
  click i25 "https://github.com/thegamecracks/COMP309-402-Group4/issues/25"
  click i26 "https://github.com/thegamecracks/COMP309-402-Group4/issues/26"
  click i27 "https://github.com/thegamecracks/COMP309-402-Group4/issues/27"
  click i28 "https://github.com/thegamecracks/COMP309-402-Group4/issues/28"
```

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
