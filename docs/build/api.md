# API and client

Deployment is 25% of the grade, so the contract below is fixed early and the feature list fills
in once `modeling.md` exists. The app shape, the response envelope, and the demo path do not
depend on which dataset we end up with.

## App

The app is FastAPI rather than the Flask the brief names; `../adr/0005-fastapi-instead-of-flask.md`
has the trade-off and what it costs the graded deployment item. Nothing below the framework line
changes with it: the endpoints, the envelopes, and the demo path are the contract.

- `packages/api/src/comp309/api/app.py` — FastAPI app; loads `models/manifest.json` and every
  `models/<candidate>.pkl` **once** at startup, not per request. Each file unpickles into a
  `ModelBundle` (`pipeline.md`) whose `pipeline` is the fitted `imblearn.pipeline.Pipeline` (or
  scikit-learn's, for a candidate without a sampler).
- `packages/api/src/comp309/api/schemas.py` — the pydantic models for every request and response
  below. This is the one place a wire shape is written on the server, and the OpenAPI document and
  `/api/docs` are generated from it; `packages/frontend/src/lib/contract.ts` is its TypeScript
  counterpart, so a change lands in both.
- `packages/api/src/comp309/api/cli.py` — the `comp309-api` entry point; serves the FastAPI app
  with `uvicorn` on `127.0.0.1:8000`, uvicorn's default, so the client's dev server calls it
  without an override (ADR 0005).
- Routes that call the pipeline are plain `def`, not `async def`: `predict_proba` is synchronous,
  and an `async` route would block the event loop for every other request while it runs.
- `packages/frontend/` — the client; `bun run --filter comp309-frontend build` writes the bundle
  to `packages/api/src/comp309/api/frontend/`, which the app serves at `GET /`.

`comp309-api` depends on `comp309-predictor`, so the bundle's class, the label constants, and the
`imbalanced-learn` dependency come from the package that trained the model rather than being
restated on the serving side.

## Endpoints

| Method | Path                 | Purpose                                                                                   |
| ------ | -------------------- | ----------------------------------------------------------------------------------------- |
| `GET`  | `/`                  | The built client, which calls `/api/models`, `/api/nodes`, and `/api/decisions`           |
| `GET`  | `/api/health`        | `{"status": "ok", "models": 16, "default": "<candidate id>"}` — first thing the demo hits |
| `GET`  | `/api/models`        | The candidate registry: ids, labels, algorithms, balances, weights, and headline scores   |
| `GET`  | `/api/nodes`         | The bundle's snap nodes, so the client can snap a click without a second copy of the list |
| `POST` | `/api/decisions`     | One candidate's decision for one row                                                      |
| `POST` | `/api/decisions/all` | Every served candidate's decision for the same row                                        |

FastAPI also serves the OpenAPI description at `GET /api/openapi.json` and an interactive page at
`GET /api/docs`. Both are generated from `schemas.py`, so they are not rows in the table above; this
file remains the written contract and the one a change is reviewed against (ADR 0005).

`GET /api/models` returns:

```json
{
  "default": "<candidate id>",
  "models": [
    {
      "id": "<candidate id>",
      "label": "VRU",
      "algorithm": "logistic_regression",
      "balance": "smote",
      "class_weight": "balanced",
      "metrics": { "precision": 0.0, "recall": 0.0, "f1": 0.0, "average_precision": 0.0, "roc_auc": 0.0 }
    }
  ]
}
```

The id names the label, algorithm, balance, and weight setting, so a caller can pick a candidate
without a second lookup. `GET /api/models?schemas=1` optionally adds `input_schema` and
`output_schema` per candidate: JSON Schema objects built from that bundle's `features`,
`categories`, and `bounds`, plus the decision envelope below. The schemas are descriptive; the
validation rules below are the contract.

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

`model` is optional; the manifest's `default` candidate (the winner copied to `models/best.pkl`)
is used when it is absent. Response:

```json
{ "decision": "VRU", "probability": 0.0, "model": "<candidate id>" }
```

`decision` is the positive class name (`VRU` or `BICYCLE`) when the probability is at least 0.5,
otherwise the negative class (`not VRU` or `not BICYCLE`). `probability` is the model's confidence
in that decision. `POST /api/decisions` builds a one-row frame in the bundle's `features` order and
calls the pipeline's `predict_proba`; both values come straight from it, and the app contains no
transform code.

`POST /api/decisions/all` takes the same feature object without `model` and returns every served
candidate:

```json
{
  "decisions": [{ "decision": "VRU", "probability": 0.0, "model": "<candidate id>" }]
}
```

The client uses this to show where the matrix agrees and where it does not.

## Validation

- Missing required feature → `400` with `{"errors": {"<feature>": "required"}}`.
- Unknown `model` id → `400` naming the accepted ids from the manifest.
- Value outside the trained bounds, or not one of the trained categories → `400` naming the field
  and what it accepts: the numeric range, or the accepted values.
- The coordinates are validated against the trained bounding box, so a point the model never saw
  a neighbour of is rejected rather than extrapolated (ADR 0003).
- Validation rules come from the `ModelBundle` the app loads (`pipeline.md`), so the API's
  accepted values are the model's own — no sidecar file to fall out of step with a retrain.
- FastAPI's own request checks (a body that is not JSON, a value of the wrong type) return `400`
  in the same `{"errors": ...}` shape rather than FastAPI's default `422`.
- Any unexpected exception returns `500` with a message and no stack trace.

## Serialization

Stage 5 pickles each candidate. Stage 6 scores the bundles, lists the served candidates in the
manifest, and copies the winner to `models/best.pkl`. `pickle` is version-sensitive across
scikit-learn and `imbalanced-learn` releases, so `uv.lock` pins the versions and the demo runs inside that
environment. A `Pipeline` is pickled with its step classes by reference, so every custom
transformer lives in an importable module of `comp309.predictor` (`pipeline.md`); a class defined
in a stage script or notebook would fail to unpickle here. A sampler is inert at predict time, so
an `imbalanced-learn` pickle still scores a single row without resampling it.

## Client

The shipped client is the Solid 2.0 app in `packages/frontend/`, built with Bun and using Leaflet
for the map (#20). It is a member of the root Bun workspace rather than the uv one, so it is
installed from the root: `bun install` once, then `bun run --filter comp309-frontend build` to
produce the bundle in `packages/api/src/comp309/api/frontend/`, which the API serves at `GET /`.
When that bundle is absent, the app logs a warning and serves only the API routes.

The client populates a candidate selector from `GET /api/models`, defaulting to the manifest's
`default`. Submitting posts to `POST /api/decisions` with the selected id; a "compare all" control
posts the same row to `POST /api/decisions/all` and shows each candidate's decision and probability
side by side. A click on the map is snapped to the nearest of the nodes `GET /api/nodes` returns. The
bundle contains training nodes that meet the
[minimum collision count](modeling.md#map-snap-threshold), so the pin lands on a training
intersection and the client posts that node's coordinates.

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
2. Load `GET /` and submit one test row through the client with the default candidate; show the
   response.
3. Switch the selector to a second candidate and submit the same row; show that the decision or
   probability moves.
4. Use "compare all" on the same row and read the matrix's agreements and disagreements.
5. Replay the same row with `curl` against `POST /api/decisions` to show the JSON contract, and open
   `GET /api/docs` to show the same contract generated from the app's models.
6. Close on the scores in `models/comparison.md` matching what was just demonstrated.
