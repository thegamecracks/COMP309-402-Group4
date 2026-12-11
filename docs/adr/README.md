# Decision records

One file per decision, numbered in the order they were taken. A record says what we chose, what we
turned down, and why, so a later reader can tell a deliberate choice from an accident. They are
read when someone wants to reopen something, and their status line is the first thing to check.

| Record                                                  | The decision, in plain words                                                   |
| ------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [0001](0001-dataset-selection.md)                       | Which dataset we use, what the label means, and which rows can carry it        |
| [0002](0002-python-monorepo.md)                         | One Python workspace with two packages, rather than one package                |
| [0003](0003-coordinate-features.md)                     | Coordinates as the location feature instead of the neighbourhood               |
| [0004](0004-stratified-split-and-model-matrix.md)       | One stratified split and a matrix of balancing, model, and weight candidates   |
| [0005](0005-fastapi-instead-of-flask.md)                | FastAPI for the API instead of the Flask the brief names                       |
| [0006](0006-fitted-artifacts-are-not-byte-stable.md)    | Which artifacts reproduce byte for byte, and which only reproduce their scores |
| [0007](0007-serve-every-candidate.md)                   | Every candidate is served and none is the default                              |
| [0008](0008-balance-tiers-instead-of-a-weights-axis.md) | Balancing is one tier per candidate, and weights never pair with a sampler     |
| [0009](0009-name-the-cyclist-label-bicycle.md)          | The cyclist label is `BICYCLE`, and the derivation consumes the raw flags      |
| [0010](0010-tune-the-served-threshold.md)               | The served decision threshold is tuned per candidate on training data          |

A record opens with its status: `accepted` and the date, plus any later revision and what
changed. 0003 supersedes 0001's feature set; 0004 supersedes 0001's evaluation split and 0003's
temporal-holdout basis; 0001's dataset, label, and exclusions still stand, which is why the
cleaning rule still cites it. 0005 supersedes only the framework named in 0002: the package split
that record chose, and the reason for it, still hold. 0006 narrows the byte-identical guarantee
`artifacts.py` states to the stages that write data; the stage contract it amends is in
`../build/pipeline.md`. 0007 supersedes only 0004's winner copy, its report-only controls, and the
manifest default: the split and the matrix that record chose still hold. 0008 supersedes 0004's
candidate matrix and the "two encoding controls" of 0007; 0004's split, tuning basis, and
evaluation protocol stand. 0009 supersedes only the name 0001 gave the secondary label. 0010
supersedes only the served threshold `modeling.md` fixed at 0.5 and the decision rule `api.md`
stated from it: the split, the matrix, and the ranking basis stand, and 0.5 remains the reference
threshold the baseline columns are measured at.

In conversation these are "the dataset decision", "the package layout decision", "the coordinate
decision", "the split-and-matrix decision", "the framework decision", "the reproducibility
decision", "the serving decision", "the balance-tier decision", "the label-name decision", and "the
threshold decision". The number is for finding the file, not for saying aloud.
