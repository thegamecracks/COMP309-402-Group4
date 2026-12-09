# Modeling

The target is vulnerable road user (VRU) involvement in a reported collision. On rows kept by
[cleaning](../data/cleaning.md), a collision is positive when `BICYCLE` or `PEDESTRIAN` is `YES`.
The [dataset documentation](../data/dataset.md#32-label--vulnerable-road-user) defines the
label, and [ADR 0003](../adr/0003-coordinate-features.md) fixes the five input fields. Coordinates
refer to the offset road-intersection nodes described by C1 in the [project scope](../brief/scope.md).

## Feature encoding and scaling

Use this preprocessing for the baseline comparison. Fit the encoder and any scaler on the
training partition and store them in the fitted pipeline.

| Input        | Encoding                                                              | Logistic regression scaling                                | Decision tree scaling |
| ------------ | --------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------- |
| `OCC_HOUR`   | One-hot encode the local hour as a category.                          | None                                                       | None                  |
| `OCC_DOW`    | One-hot encode the weekday name.                                      | None                                                       | None                  |
| `OCC_MONTH`  | One-hot encode the month name.                                        | None                                                       | None                  |
| `LAT_WGS84`  | Pass the numeric latitude through without spatial feature expansion.  | Standardize with the training mean and standard deviation. | None                  |
| `LONG_WGS84` | Pass the numeric longitude through without spatial feature expansion. | Standardize with the training mean and standard deviation. | None                  |

One-hot encoding lets each hour, weekday, and month have its own effect. A cyclic hour alternative
uses a sine and cosine pair to keep the hours on either side of midnight adjacent. Compare that
alternative with the one-hot baseline while holding the split and other inputs fixed. The API
accepts coordinates in their original units and uses the raw training bounds stored in the bundle.

## Excluded fields

Under A3 in the [project scope](../brief/scope.md#assumptions), a feature must be available when
the client requests a prediction. The table covers the remaining snapshot fields and the labels
created by cleaning.

| Field                                   | Reason for exclusion                                                                                                                         |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `OBJECTID`                              | Snapshot-specific portal row identifier. It exists only for a recorded row (A3).                                                             |
| `EVENT_UNIQUE_ID`                       | TPS occurrence identifier retained for deduplication and traceability. There is no occurrence ID when the client requests a prediction (A3). |
| `OCC_DATE`                              | Retained for date validation. `OCC_MONTH` and `OCC_DOW` already supply the selected calendar inputs, and `OCC_HOUR` supplies the local hour. |
| `OCC_YEAR`                              | Used to partition the data chronologically. The model uses recurring time inputs so it can score dates in future years.                      |
| `DIVISION`                              | Police division is a coarser location description. ADR 0003 uses the offset coordinates as the location inputs.                              |
| `HOOD_158`                              | Identifier for the same neighbourhood described by `NEIGHBOURHOOD_158`.                                                                      |
| `NEIGHBOURHOOD_158`                     | Used for exploration. ADR 0003 selects offset coordinates for the model and map client.                                                      |
| `x`                                     | Web Mercator easting for the same location supplied by `LONG_WGS84`.                                                                         |
| `y`                                     | Web Mercator northing for the same location supplied by `LAT_WGS84`.                                                                         |
| `FATALITIES`                            | Number of deaths recorded after the collision (A3).                                                                                          |
| `INJURY_COLLISIONS`                     | Whether the collision caused an injury, recorded after the event (A3).                                                                       |
| `FTR_COLLISIONS`                        | Whether the collision involved a failure to remain, recorded after the event (A3).                                                           |
| `PD_COLLISIONS`                         | Whether property damage was recorded for the collision (A3).                                                                                 |
| `AUTOMOBILE`, `MOTORCYCLE`, `PASSENGER` | Participant flags observed once the collision occurs. Using them would leak information about who was involved (A3).                         |
| `BICYCLE`, `PEDESTRIAN`                 | Participant flags that directly define the VRU target and are observed once the collision occurs (A3).                                       |
| `VRU`, `BICYCLE_LABEL`                  | Derived training labels for VRU and cyclist involvement, respectively. Both depend on post-collision participant flags (A3).                 |

## Class imbalance

Use `class_weight="balanced"` as the baseline for both logistic regression and the decision tree.
Compare it with separate SMOTE and ADASYN candidates for each estimator. Each candidate uses a
single balancing method. Fit the samplers inside the candidate pipelines on training rows only.
For the resampled candidates, record the representation used for neighbour distances and how the
sampler handles the time categories. Synthetic samples do not contribute to the node counts or
coordinate bounds stored in the bundle.

Score candidates on the same untouched validation rows at the observed class balance. Compare
positive-class precision and recall from the confusion matrices, along with average precision and
ROC AUC. Keep each fitted candidate in a separate `models/` bundle named for its estimator and
balancing method so the group can showcase it later. Add encoding or split to the filename when
needed to distinguish variants. The selected bundle is also copied to `models/best.pkl` for the API.

The encoding comparison, final balancing choice, and final evaluation protocol are pending.

## Map snap threshold

Use **N = 3 training collisions per node**. Group the cleaned training rows by the exact
`(LAT_WGS84, LONG_WGS84)` pair and keep pairs whose counts are at least N. Include these pairs in
the model bundle for [`GET /nodes`](api.md#endpoints). The frontend snaps a pin to the nearest
returned node using geographic distance.

The measurement uses every cleaned row in the documented 2014–2024 training partition
([`dataset.md` §3.8](../data/dataset.md#38-split)).
Each distinct training intersection represents one potential click and has equal weight. For each
candidate N, measure the great-circle distance from every intersection to its nearest eligible
node. An intersection that remains eligible moves zero metres. This measures displacement at
historical intersections and leaves the held-out years available for final model evaluation.

Choose the largest N whose 95th-percentile movement stays within the **169.3 m** 95th-percentile
spacing between a training node and its nearest distinct neighbour in the full training network.
This uses the spacing already observed at the same percentile as the reference for pin movement.

| N   | Eligible nodes | 95th-percentile movement (m) |
| --- | -------------- | ---------------------------- |
| 1   | 18,303         | 0.0                          |
| 2   | 16,203         | 97.0                         |
| 3   | 14,358         | 146.8                        |
| 4   | 12,741         | 193.0                        |

N = 3 retains 14,358 nodes and stays within the measured reference. N = 4 exceeds it, and every
larger N can only remove nodes and increase the distance to the nearest eligible node. If the
training partition changes, rerun the measurement before rebuilding the node list.

From the repository root, run `uv run python scripts/measure_snap_threshold.py`. The
[script](../../scripts/measure_snap_threshold.py) prints the selected N and the measurements above.
