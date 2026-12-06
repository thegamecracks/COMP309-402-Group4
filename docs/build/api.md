# API and client

Deployment is 25% of the grade, so the contract below is fixed early and the feature list fills
in once `modeling.md` exists. The app shape, the response envelope, and the demo path do not
depend on which dataset we end up with.

## App

- `packages/api/src/comp309/api/app.py` — Flask app; loads `models/best.pkl` **once** at startup,
  not per request. The file unpickles into a `ModelBundle` (`pipeline.md`) whose `pipeline` is the
  fitted scikit-learn `Pipeline`.
- `packages/api/src/comp309/api/cli.py` — the `comp309-api` entry point; serves the app.
- `packages/frontend/` — the client; `bun run --filter comp309-frontend build` writes the bundle
  that the app serves at `GET /`.

`comp309-api` depends on `comp309-predictor`, so the bundle's class and the label constants come
from the package that trained the model rather than being restated on the serving side.

## Endpoints

| Method | Path       | Purpose                                                                                   |
| ------ | ---------- | ----------------------------------------------------------------------------------------- |
| `GET`  | `/`        | The built client, which posts to `/predict`                                               |
| `GET`  | `/health`  | `{"status": "ok", "model": "<pickle filename>"}` — first thing the demo hits              |
| `GET`  | `/nodes`   | The bundle's snap nodes, so the client can snap a click without a second copy of the list |
| `POST` | `/predict` | JSON in, JSON out                                                                         |

`POST /predict` request — one flat object of feature name → value:

```json
{ "<feature>": "<value>", "...": "..." }
```

Response:

```json
{ "prediction": "<label>", "probability": 0.0, "model": "<pickle filename>" }
```

`prediction` is the class the model chooses; `probability` is its confidence in that class.
`POST /predict` builds a one-row frame in the bundle's `features` order and calls the pipeline's
`predict_proba`; both values come straight from it, and the app contains no transform code.

## Validation

- Missing required feature → `400` with `{"errors": {"<feature>": "required"}}`.
- Value outside the trained bounds, or not one of the trained categories → `400` naming the field
  and what it accepts: the numeric range, or the accepted values.
- The coordinates are validated against the trained bounding box, so a point the model never saw
  a neighbour of is rejected rather than extrapolated (ADR 0003).
- Validation rules come from the `ModelBundle` the app loads (`pipeline.md`), so the API's
  accepted values are the model's own — no sidecar file to fall out of step with a retrain.
- Any unexpected exception returns `500` with a message and no stack trace.

## Serialization

Stage 5 pickles each candidate; the winner is copied to `models/best.pkl`. `pickle` is
version-sensitive across scikit-learn releases, so `uv.lock` pins the version the pickle was
written with and the demo runs inside that environment. A `Pipeline` is pickled with its step
classes by reference, so every custom transformer lives in an importable module of
`comp309.predictor` (`pipeline.md`); a class defined in a stage script or notebook would fail to
unpickle here.

## Client

The shipped client is the Solid 2.0 app in `packages/frontend/`, built with Bun and using Leaflet
for the map (#20). It is a member of the root Bun workspace rather than the uv one, so it is
installed from the root: `bun install` once, then `bun run --filter comp309-frontend build` to
produce the bundle the API serves at `GET /`.

A click on the map is snapped to the nearest of the nodes `GET /nodes` returns — the training
nodes with at least N collisions, with N decided in #10 — so the pin lands visibly on an
intersection and the posted point is one the model has seen rather than an interpolation between
nodes.

The single-process path — one `uv run comp309-api` serving the built client — is the demo path,
because it is one process and one URL to show. For development the two halves run
separately (`uv run comp309-api` and `bun run --filter comp309-frontend dev`) with the client
configured to call the API's origin; that loop is not part of the class demo.

Postman stays useful for replaying raw requests and is not the graded artifact. `GET /` belongs to
the client, so the Flask app serves its build and nothing else.

Whatever the client, the demo posts **held-out test rows** — values the model never saw — and
shows the prediction beside the row's true label.

## Demo path

1. `bun run --filter comp309-frontend build`, then `uv run comp309-api`, both from the root;
   `GET /health`.
2. Load `GET /` and submit one test row through the client; show the response.
3. Replay the same row with `curl` to show the JSON contract.
4. Post a handful of test rows and read the predictions against their true labels.
5. Close on the scores in `models/comparison.md` matching what was just demonstrated.
