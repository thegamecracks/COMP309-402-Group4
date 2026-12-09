# Coordinate features instead of neighbourhood

**Status: accepted 2026-11-26. Supersedes ADR 0001's feature set; its dataset, label rule, and
exclusions stand.** Every figure below is re-derived from the committed snapshot by
`../../scripts/verify_adr_0003.py` rather than typed by hand. **Revised 2026-12-06:** the snap
radius N is derived in #10, not #12; #12 builds the node list from it. **Revised 2026-12-09:** the
current evaluation split is ADR 0004's stratified split; the encoding comparison below was
measured under ADR 0001's temporal holdout and remains the feature-selection evidence. The 99.60%
test-pairs figure is a property of that holdout.

ADR 0001 made `NEIGHBOURHOOD_158` the location feature. That forced the API to enumerate 158
category values, and it made a map click impossible to serve honestly: the dataset carries no
neighbourhood polygons, so an arbitrary point can only be mapped to a hood by a nearest-row
lookup — the coordinates with extra steps and a coarser answer. The file does carry the offset
coordinates for every located row. We take `LAT_WGS84` and `LONG_WGS84` as the location feature
and drop the neighbourhood from the model's inputs.

## Decision

- **Features.** `OCC_HOUR`, `OCC_DOW`, `OCC_MONTH`, `LAT_WGS84`, `LONG_WGS84`. Nothing else, as in
  ADR 0001's rule: all five are known before a collision and all five can be supplied by a client.
- **Raw coordinates.** No basis expansion and no derived neighbourhood. The tree gains the most
  from this and the linear model loses about 0.04 AUC against the neighbourhood encoding; we take
  the simpler encoding rather than the best one.
- **Neighbourhood stays** for exploration, the descriptive figures, and the ablation baseline — not
  as a model input.
- **Validation is a box.** The API accepts a point inside the training bounding box and returns
  `400` outside it. The client snaps a pin to the nearest training node with at least N
  collisions; #10 derives N from the collision counts, and #12 builds the node list from it.
- **One artifact.** The file the API loads is the single source of truth for the accepted ranges.
  There is no sidecar feature-spec file to drift from it.

## Considered options

Temporal holdout as in ADR 0001 (train 2014–2024, test 2025–2026; ADR 0004 later replaced the
split). All rows are logistic regression or a depth-10, leaf-100 tree over `OCC_HOUR`, `OCC_DOW`,
`OCC_MONTH` plus the encoding named. AUC on the held-out years:

| Spatial encoding                      | LR · VRU     | LR · `BICYCLE` | Tree · VRU | Tree · `BICYCLE` | Verdict                                                                                           |
| ------------------------------------- | ------------ | -------------- | ---------- | ---------------- | ------------------------------------------------------------------------------------------------- |
| `NEIGHBOURHOOD_158` one-hot           | 0.658        | 0.780          | 0.555      | 0.666            | baseline; no polygons, so a click cannot be mapped to it                                          |
| **raw coordinates**                   | 0.623        | 0.738          | **0.640**  | **0.761**        | **chosen**                                                                                        |
| coordinates + quadratic terms         | 0.628        | 0.749          | —          | —                | rejected: recovers little for the added terms                                                     |
| coordinates + spline basis (12 knots) | 0.644        | 0.771          | —          | —                | rejected: closest to the hood and still below it, for more machinery                              |
| coordinates + hood one-hot            | 0.657        | 0.779          | 0.641      | 0.763            | rejected: the hood does the work and brings the 158 values back                                   |
| 40×40 quantile grid                   | not recorded | not recorded   | —          | —                | tried; its AUC moved in the third decimal between runs, so it is not a figure this ADR can assert |

## Consequences

- **The tree becomes the recommendation.** Coordinates hand the tree 0.085 on VRU and 0.095 on
  `BICYCLE`, and the tree on coordinates beats the linear model on both labels. ADR 0001's
  "logistic regression wins on the main label" is superseded: #15 scores both models and #16 picks
  the winner on the measured numbers, not on this paragraph.
- **ADR 0001's model figures are fitted without `OCC_HOUR`,** despite its Decision listing it as a
  feature. The figures here include it, which is why the neighbourhood baseline reads 0.658/0.780
  against ADR 0001's 0.652/0.780.
- **The 158-value enumeration leaves the API.** Validation becomes a bounding box, and the
  client's accepted area is the box the model was trained on.
- **A click between nodes is an interpolation.** Under the temporal holdout, 99.60% of test rows
  sit on a coordinate pair that also occurs in training, so the measured AUC describes the offset
  intersections, not an arbitrary point. A click off a node is interpolated from its neighbours, and every output and demo answer
  says "the intersections around here", never "this address" (C1).
- **Coordinates are not a hood lookup in disguise.** 2,233 coordinate pairs straddle more than one
  neighbourhood, so the encoding carries detail the hood cannot.
- **The feature-selection evidence moves.** The encoding comparison in `../build/modeling.md`
  replaces the slide range that compared spatial encodings, and it is the graded feature-selection
  evidence ADR 0001's criterion 3 traded away.
