# Decision records

One file per decision, numbered in the order they were taken. A record says what we chose, what we
turned down, and why, so a later reader can tell a deliberate choice from an accident. They are
read when someone wants to reopen something, and their status line is the first thing to check.

| Record                                            | The decision, in plain words                                                 |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| [0001](0001-dataset-selection.md)                 | Which dataset we use, what the label means, and which rows can carry it      |
| [0002](0002-python-monorepo.md)                   | One Python workspace with two packages, rather than one package              |
| [0003](0003-coordinate-features.md)               | Coordinates as the location feature instead of the neighbourhood             |
| [0004](0004-stratified-split-and-model-matrix.md) | One stratified split and a matrix of balancing, model, and weight candidates |

A record opens with its status: `accepted` and the date, plus any later revision and what
changed. 0003 supersedes 0001's feature set; 0004 supersedes 0001's evaluation split and 0003's
temporal-holdout basis; 0001's dataset, label, and exclusions still stand, which is why the
cleaning rule still cites it.

In conversation these are "the dataset decision", "the package layout decision", "the coordinate
decision", and "the split-and-matrix decision". The number is for finding the file, not for
saying aloud.
