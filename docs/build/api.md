# API and client

Deployment is 25% of the grade, so the contract below is fixed early and the feature list fills
in once `modeling.md` exists. The app shape, the response envelope, and the demo path do not
depend on which dataset we end up with.

## App

The app is FastAPI rather than the Flask the brief names; `../adr/0005-fastapi-instead-of-flask.md`
has the trade-off and what it costs the graded deployment item. Nothing below the framework line
changes with it: the endpoints, the envelopes, and the demo path are the contract.

- `packages/api/src/comp309/api/app.py` — FastAPI app; `create_app(models_dir=...)` takes the
  directory it serves from and loads `models/manifest.json`, every `models/<candidate>.pkl`, and
  `models/test-rows.json` in its lifespan, **once** at startup rather than per request, into
  `app.state.registry`. Each pickle unpickles into a `ModelBundle` (`pipeline.md`) whose `pipeline`
  is the fitted `imblearn.pipeline.Pipeline` (or scikit-learn's, for a candidate without a
  sampler); the rows load through the same schema stage 6 wrote them with.
- `packages/api/src/comp309/api/routers/` — one module per domain, each owning the pydantic models
  for the requests and responses it serves. The OpenAPI document and `/api/docs` are generated from
  those models. `packages/frontend/src/api/` is generated from that document by Orval, so the
  client's request and response types are the routers' own models rather than a hand-written copy
  (§Client). The registry's models
  come from `comp309.predictor.evaluation` rather than being restated here, because the manifest
  they describe is written by the predictor and the wire shape must not drift from it.
- `packages/api/src/comp309/api/registry.py` — the accessor over `app.state.registry`, and the
  `503` an unbuilt checkout gets from every route that needs a model. Loading lives in
  `comp309.predictor.serving`, so what counts as a servable directory is one definition.
- `comp309.predictor.serving` — the seam the app loads through. `load_registry` returns a
  `Registry` of `ServedModel`s, each pairing a manifest row with its bundle and answering
  `probability` and `decision`; `validate_row` returns the reasons a bundle cannot score a row.
  The models come from `comp309.predictor.evaluation`, so the route's response model and the
  artifact it reads are one definition.
- `packages/api/src/comp309/api/cli.py` — the `comp309-api` entry point, a click group with two
  commands. With no subcommand it serves the FastAPI app with `uvicorn` on `127.0.0.1:8000`,
  uvicorn's default, so the client's dev server calls it without an override (ADR 0005); it passes
  `reload=True` over every package directory, so an edit restarts the server during development.
  `uv run comp309-api openapi` instead prints the OpenAPI document to stdout, which is what
  regenerates `packages/frontend/openapi.json` (see §Client). Neither command takes a host or port
  argument: the binding and the `Host` allow-list are fixed (`packages/api/README.md`).
- Routes that call the pipeline are plain `def`, not `async def`: `predict_proba` is synchronous,
  and an `async` route would block the event loop for every other request while it runs.
- `packages/frontend/` — the client; `bun run --filter comp309-frontend build` writes the bundle
  to `packages/api/src/comp309/api/frontend/`, which the app serves at `GET /`.

`comp309-api` depends on `comp309-predictor`, so the bundle's class, the label constants, and the
`imbalanced-learn` dependency come from the package that trained the model rather than being
restated on the serving side.

## Endpoints

| Method | Path                 | Purpose                                                                                     |
| ------ | -------------------- | ------------------------------------------------------------------------------------------- |
| `GET`  | `/`                  | The built client, which calls `/api/models`, `/api/nodes`, and `/api/decisions`             |
| `GET`  | `/api/health`        | `{"status": "ok", "models": 17}` — first thing the demo hits                                |
| `GET`  | `/api/models`        | The candidate registry: ids, labels, algorithms, tiers, encodings, cutoffs, and scores      |
| `GET`  | `/api/nodes`         | The bundle's snap nodes and trained bounding box, so the map needs no second copy of either |
| `GET`  | `/api/test-rows`     | The sample of held-out rows the client offers, with both of their true labels               |
| `POST` | `/api/decisions`     | One candidate's decision for one row                                                        |
| `POST` | `/api/decisions/all` | Every served candidate's decision for the same row                                          |

FastAPI also serves the OpenAPI description at `GET /api/openapi.json`, an interactive page at
`GET /api/docs`, and the same description rendered by ReDoc at `GET /api/redoc`. All three are
generated from the routers' pydantic models, so they are not rows in the table above; this file
remains the written contract and the one a change is reviewed against (ADR 0005).

`GET /api/models` returns:

```json
{
  "test": {
    "rows": 69983,
    "sha256": "<the digest stage 4 locked>",
    "labels": {
      "VRU": { "positives": 3196, "rate": 0.045668 },
      "BICYCLE": { "positives": 1314, "rate": 0.018776 }
    }
  },
  "models": [
    {
      "id": "<candidate id>",
      "label": "VRU",
      "algorithm": "logistic_regression",
      "tier": "smote",
      "encoding": "cyclic",
      "threshold": 0.0,
      "metrics": {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "average_precision": 0.0,
        "average_precision_ci": { "low": 0.0, "high": 0.0 },
        "roc_auc": 0.0
      }
    }
  ]
}
```

The id names the label, algorithm, and tier, so a caller can pick a candidate without a second
lookup. `tier` is `smote`, `adasyn`, `weighted`, or `none`, and `encoding` is `onehot` or `cyclic`:
every tier encodes cyclically except the single one-hot candidate, which is the ablation partner of
the `none` cell. `class_weight` and `control` are not on the wire because both follow from those
two fields (`adr/0008`). `threshold` is the cutoff the candidate turns a probability into a
decision at: stage 5 selects it on out-of-fold training predictions, so it differs per candidate
and is not 0.5 (`adr/0010`). `average_precision_ci` is the
paired bootstrap interval on the locked test set: two candidates whose intervals overlap cannot be
ranked by this test, and a client that sorts by `average_precision` should say so rather than
present the ordering as decisive.

`models` is every candidate in the manifest's order — the `VRU` group, then the `BICYCLE`
group, each sorted by test average precision descending. Average precision is only comparable
within a label, because the two labels have different positive rates, so the ordering never
interleaves them. A caller may re-sort; the order exists so `models/comparison.md`, a `curl`, and
the client agree without a query parameter to keep in sync.

`test` describes the rows those scores were measured on, so a client can caption them without a
second request.

`GET /api/models?schemas=1` is specified but not implemented: it will add `input_schema` and
`output_schema` per candidate, built from that bundle's `features`, `categories`, and `bounds`,
plus the decision envelope below. The schemas are descriptive; the validation rules below are the
contract.

`POST /api/decisions` request — one flat object of feature name → value, plus an optional candidate:

```json
{
  "OCC_HOUR": 8,
  "OCC_DOW": "Monday",
  "OCC_MONTH": "January",
  "LAT_WGS84": 43.65,
  "LONG_WGS84": -79.38,
  "model": "<candidate id>"
}
```

`model` is required: there is no default candidate, because choosing one would rank two labels
against each other (`../adr/0007-serve-every-candidate.md`). A client that wants to start from the
best-scoring candidate reads the first entry of its label's group in `GET /api/models`. Response:

```json
{ "decision": "VRU", "probability": 0.0, "threshold": 0.0, "model": "<candidate id>" }
```

`decision` is the positive class name (`VRU` or `BICYCLE`) when the probability is at least the
candidate's `threshold`, otherwise the negative class (`not VRU` or `not BICYCLE`). `probability`
is the model's confidence in that decision, unrounded, so the value a `curl` shows is the value the
pipeline returned. `threshold` is the cutoff that decision was taken at, echoed so a response
reads without a second lookup into `GET /api/models`; two candidates disagreeing on one row can
differ in the probability, the cutoff, or both.
`ServedModel.probability` builds a one-row frame in the bundle's `features` order and reads the
positive class's `predict_proba` column; `ServedModel.decision` names it at the manifest row's
cutoff. The app contains no transform code.

`POST /api/decisions/all` takes the same feature object without `model` and returns every served
candidate:

```json
{
  "decisions": [{ "decision": "VRU", "probability": 0.0, "threshold": 0.0, "model": "<candidate id>" }]
}
```

The client uses this to show where the matrix agrees and where it does not. The row is validated
once, against the first candidate's bundle, because the registry refuses a directory whose bundles
disagree about the accepted values.

`GET /api/nodes` returns the bundle's snap nodes and the bounding box the API validates a point
against, both named so a client cannot transpose a pair:

```json
{
  "nodes": [{ "lat": 43.586487, "lng": -79.540454 }],
  "bounds": {
    "south": 43.5864869503928,
    "north": 43.8531638931327,
    "west": -79.6392473469942,
    "east": -79.1220439585855
  }
}
```

`bounds` is the box `POST /api/decisions` accepts a point inside, taken from the bundle the app
loaded rather than from a copy the client keeps, so a retrain moves the map's region and the
server's rule together. Its edges are the bundle's `(low, high)` pair per coordinate column,
named by compass direction; the values are unrounded, because a comparison against a rounded edge
would reject a point the API accepts. The client draws no region and accepts no click until this
response arrives.

`GET /api/test-rows` returns the artifact stage 6 writes, so a client can predict a row the model
never saw and read the decision beside the row's own label:

```json
{
  "test": { "rows": 69983, "sha256": "<the digest stage 4 locked>", "labels": { "VRU": {}, "BICYCLE": {} } },
  "seed": 42,
  "sampled": 250,
  "rows": [
    {
      "index": 340,
      "OCC_HOUR": 20,
      "OCC_DOW": "Tuesday",
      "OCC_MONTH": "May",
      "LAT_WGS84": 43.6660597051634,
      "LONG_WGS84": -79.3850327474512,
      "VRU": true,
      "BICYCLE": true
    }
  ]
}
```

`test` is the same object `GET /api/models` returns, so a client captions the table with the
digest its scores were measured on without a second request. `index` is the row's position in the
locked test partition and `rows` is ordered by it. The five feature fields are
`POST /api/decisions/all`'s own, so a row copies into a request unchanged; `EVENT_UNIQUE_ID` is
not on the wire, because an offence number is a lookup key nothing here needs (`dataset.md`
§3.3). The labels are booleans keyed by the manifest's label names, so a client compares a
candidate's `label` against the row rather than parsing a decision string.

The sample is drawn once by stage 6 rather than sampled per request: 250 rows, half of them VRU
positive, because VRU is 4.6% positive on the split and an unbiased draw would bury the rows worth
showing. There is no query parameter and no paging — the whole sample arrives in one response and
the client filters it.

## Validation

- The request's shape is FastAPI's: a missing, mistyped, boolean, or unknown field is `422` with
  the body the request model generates (`{"detail": [{"loc", "msg", "type"}]}`). Extra fields
  are refused rather than ignored, because a post-occurrence field must not be accepted just
  because the body carries it (A3).
- The model's rules are the bundle's, and they are a `400` with `{"detail": "<field>: <reason>"}`:
  - Unknown `model` id → `400` naming the accepted ids from the manifest.
  - Value outside the trained bounds, or not one of the trained categories → `400` naming the
    field and what it accepts: the numeric range, or the accepted values.
  - The coordinates are validated against the trained bounding box, so a point the model never saw
    a neighbour of is rejected rather than extrapolated (ADR 0003).
- Validation rules come from the `ModelBundle` the app loads (`pipeline.md`), so the API's
  accepted values are the model's own — no sidecar file to fall out of step with a retrain.
- A missing `models/manifest.json` returns `503` from every route that needs a model and
  `{"models": 0}` from `GET /api/health`, so an unevaluated checkout is a visible deployment state
  rather than a crash.
- A manifest that names a bundle the directory does not hold, or a bundle that will not unpickle,
  stops startup: the app would otherwise serve part of the matrix as if it were the whole one.
- A missing `models/test-rows.json`, or one whose `test` block disagrees with the manifest's, stops
  startup for the same reason: the matrix would be served while the table captioned by it was
  empty, or would offer rows from a partition the scores were never measured on. A missing
  manifest is still the lenient case above, so an unevaluated checkout reports `503` rather than
  crashing.
- Any unexpected exception returns FastAPI's default `500` with a message and no stack trace.

## Serialization

Stage 5 pickles each candidate. Stage 6 scores every bundle on the locked test set and writes the
served artifacts: `models/evaluation.json`, its own record of all seventeen candidates,
`models/manifest.json`, the served subset in the shape above, and `models/test-rows.json`, the
sample of the split those scores describe, drawn with the split's own seed so a rerun rewrites it
identically. The manifest carries each candidate's
cutoff, because the API cannot decide without it and a sidecar file could fall out of step with a
refit; the bundle does not, because the cutoff is a per-candidate measurement rather than a
property of the training matrix. The app loads both through
`comp309.predictor.serving.load_registry`, the same rule stage 6 loads by, so the served subset and
the directory it lives in cannot disagree without the load failing. `pickle` is version-sensitive
across scikit-learn and `imbalanced-learn` releases, so `uv.lock` pins the versions and the demo
runs inside that environment. A `Pipeline` is pickled with its step classes by reference, so every custom
transformer lives in an importable module of `comp309.predictor` (`pipeline.md`); a class defined
in a stage script or notebook would fail to unpickle here. A sampler is inert at predict time, so
an `imbalanced-learn` pickle still scores a single row without resampling it.

## Client

The shipped client is the Solid 2.0 app in `packages/frontend/`, built with Bun and using Leaflet
for the map (#20). It is a member of the root Bun workspace rather than the uv one, so it is
installed from the root: `bun install` once, then `bun run --filter comp309-frontend build` to
produce the bundle in `packages/api/src/comp309/api/frontend/`, which the API serves at `GET /`.
When that bundle is absent, the app logs a warning and serves only the API routes.

The client's requests go through `packages/frontend/src/api/`, which Orval generates from the app's
OpenAPI document: one hook per route, with the request and response types taken from the routers'
pydantic models. That directory is generated output, so a route or envelope change is made in the
API and regenerated rather than edited there, and there is no second copy of the wire shapes to
keep in step. `packages/frontend/src/lib/api.ts` keeps only the unwrapping FastAPI's validation
body needs. The one place a request does not go through a generated hook is the decision request:
`src/lib/use-auto-predict.ts` wraps the generated `makeDecisionWithAllModels` call in a `useQuery`,
because the row has to be re-fetched on a key change rather than fired as a mutation. The wire call,
URL, and body are still the generated ones.

The bindings are regenerated with `bun run --filter comp309-frontend orval:generate`. That script
asks the app for its document (`comp309-api openapi`), writes it to
`packages/frontend/openapi.json`, and runs Orval over it, so the hooks a reviewer diffs are the ones
that document produced and a route change arrives with its generated types in the same commit. The
document is a build artifact and git ignores it; the generated `src/api/` beside it is what the
repository carries. `orval.config.ts` reads that file beside a live
`http://localhost:8000/api/openapi.json`, and the Orval build itself is committed under
`packages/frontend/vendored/` (`packages/frontend/vendored/README.md`) because the published release
still emits Solid 1.x imports.

The map fills the width behind two floating cards on its right edge, the same way the held-out rows
float over its left edge: Leaflet measures its container once, so overlays rather than resizing keep
the map from redrawing at an old width. The top-right inputs card holds the hour, day, month,
snap toggle and legend, coordinates, scope warning, map-data error, and request preview, with the
predicting/updating spinner at its top. The wider bottom-right card lists every served candidate, grouped under `VRU`
and `BICYCLE` headings in manifest order, so the two labels are never compared as one flat list.
Each row shows the full candidate id, test average precision, and the candidate's cutoff; once a row is predicted, it adds the probability and the normalized
`yes`/`no` answer for that candidate's own label, with the raw decision string in a tooltip.

The rows are fetched once on mount, so the first open is instant. Clicking a row fills the hour,
day, month, and the row's own coordinates — never a snapped node, which would move the prediction
off the row the labels describe — and the request that any input change already sends is that row.
While the request still carries the row's five values, the model card heads with the row's number,
both true-label pills, and whether the top-ranked candidate matched; each candidate row is tinted
faint green or red for a match or miss against the label it predicts, with `✔`/`✗` markers so the
verdict is not colour-only. Every edit to the inputs clears the selection, and the panel compares
the fields rather than trusting the click, so those marks disappear as soon as the request moves off
the row.

The client reads `GET /api/models` and treats its first entry as the top-ranked VRU candidate for the
header and request preview, while the model card lists every served candidate. There is no
candidate selector and no submit control: every input feeds one row, and the client posts it to
`POST /api/decisions/all` whenever it changes, so the map, the hour slider, and both selects all
update the card. A leading request goes out immediately and changes inside a 250 ms window are
coalesced into one trailing request carrying the newest values, so dragging the slider sends nothing
until it stops; at most one request is in flight, and a row changed mid-flight is sent when that
request settles. The response carries every candidate's decision, probability, and cutoff, so each
row reads from the same batch and the header and rows can never disagree. The previous batch stays
on screen while the next request is in flight, with only the probability and answer cells dimmed.
`POST /api/decisions` is not called by the client; the demo shows it with `curl` and
`packages/api/tests/test_decisions.py` covers it. Every training node `GET /api/nodes` returns is
drawn as a grey dot, independent of the snap toggle. The toggle is on by default and disabled when
that response fails; it decides whether a map click posts the nearest training node or the raw
click. The blue pin always marks the raw click and stays put when the toggle flips. With snapping
on and an in-bounds click, the node sent to the API gets a blue ring and white centre, and the
coordinates line reads `Coordinates: <raw> (nearest: <snapped>)` when the two differ. While snapping
is on, hovering inside the box draws a dashed line from the cursor to the nearest node with a
lighter hollow preview ring; the preview disappears on pointer-out, when snapping is turned off,
or when the cursor is on the node (the ring stays). Out-of-bounds clicks are never snapped and keep
`Selected point: ...`; test-row picks stay raw so their label comparison is not moved off the row. The blue box around the nodes is the `bounds` from the same
response, so the region the map draws is the one the API validates against. The bundle contains
training nodes that meet the [minimum collision count](modeling.md#map-snap-threshold), so a
snapped click lands on a training intersection and the client posts that node's coordinates.

The single-process path — one `uv run comp309-api` serving the built client — is the demo path,
because it is one process and one URL to show. For development the two halves run
separately (`uv run comp309-api` and `bun run --filter comp309-frontend dev`) with the client
configured to call the API's origin; that loop is not part of the class demo.

Postman stays useful for replaying raw requests and is not the graded artifact. `GET /` belongs to
the client, so the FastAPI app serves its build and nothing else. During development the two
halves run separately: the client's dev server calls `http://localhost:8000` directly, while a
build uses relative paths because the API serves it from its own origin.

Whatever the client, the demo posts **held-out test rows** — values the model never saw — and
shows the decision beside the row's true label.

## Demo path

1. `bun run --filter comp309-frontend build`, then `uv run comp309-api`, both from the root;
   `GET /api/health`.
2. Open the row drawer, filter it to VRU positives, and click a row: the model card predicts for
   every candidate without a submit step, shows the row's true labels and the top-ranked candidate's
   match, and adds each candidate's probability and `yes`/`no` answer beside its cutoff. Show the
   green and red row tints for the candidates that matched or missed.
3. Read the grouped VRU and BICYCLE rows to show that average precision is only compared within a
   label, and that the full candidate names identify each training configuration.
4. Click a second row and watch the card follow; then drag the hour slider to show the expected
   answer and row tints disappear, because the inputs no longer describe that row.
5. Click a training intersection inside the blue box, which is the same path for a row nobody has
   held out.
6. Replay the same row with `curl` against `POST /api/decisions` to show the JSON contract, and open
   `GET /api/docs` to show the same contract generated from the app's models.
7. Close on the scores in `models/comparison.md` matching what was just demonstrated.
