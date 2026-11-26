# API and client

Deployment is 25% of the grade, so the contract below is fixed early and the feature list fills
in once `modeling.md` exists. The app shape, the response envelope, and the demo path do not
depend on which dataset we end up with.

## App

- `packages/api/src/comp309/api/app.py` — Flask app; loads `models/best.pkl` **once** at startup,
  not per request.
- `packages/api/src/comp309/api/cli.py` — the `comp309-api` entry point; serves the app.
- `packages/frontend/` — the client; `bun run build` writes the bundle that the app serves at
  `GET /`.

`comp309-api` depends on `comp309-predictor`, so the API imports the feature spec's loader and the
label constants from the package that wrote them rather than restating them.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | The built client, which posts to `/predict` |
| `GET` | `/health` | `{"status": "ok", "model": "<pickle filename>"}` — first thing the demo hits |
| `POST` | `/predict` | JSON in, JSON out |

`POST /predict` request — one flat object of feature name → value:

```json
{"<feature>": "<value>", "...": "..."}
```

Response:

```json
{"prediction": "<label>", "probability": 0.0, "model": "<pickle filename>"}
```

`prediction` is the class the model chooses; `probability` is its confidence in that class. Both
come straight from the pickled pipeline, so the API never re-derives a transform.

## Validation

- Missing required feature → `400` with `{"errors": {"<feature>": "required"}}`.
- Value outside the trained range or not in the known category set → `400` naming the field and
  the accepted values.
- Validation rules come from the feature spec written in stage 3 (`pipeline.md`), so the API's
  accepted values cannot drift from training. The API reads that spec through its dependency on
  `comp309-predictor`, the same package that writes it.
- Any unexpected exception returns `500` with a message and no stack trace.

## Serialization

Stage 5 pickles each candidate; the winner is copied to `models/best.pkl`. `pickle` is
version-sensitive across scikit-learn releases, so `uv.lock` pins the version the pickle was
written with and the demo runs inside that environment.

## Client

The shipped client is the Solid 2.0 app in `packages/frontend/`, built with Bun and using Leaflet
for the map (#20). It is a separate toolchain from the uv workspace: `bun install` once, then
`bun run build` to produce the bundle the API serves at `GET /`.

The single-process path — one `uv run comp309-api` serving the built client — is the demo path,
because C4 asks for one clean checkout with the network off. For development the two halves run
separately (`uv run comp309-api` and `bun run dev`) with the client configured to call the API's
origin; that loop is not part of the graded demo.

Postman stays useful for replaying raw requests and is not the graded artifact. `GET /` belongs to
the client, so the Flask app serves its build and nothing else.

Whatever the client, the demo posts **held-out test rows** — values the model never saw — and
shows the prediction beside the row's true label.

## Demo path

1. `bun run build` in `packages/frontend/`, then `uv run comp309-api` from the root; `GET /health`.
2. Load `GET /` and submit one test row through the client; show the response.
3. Replay the same row with `curl` to show the JSON contract.
4. Post a handful of test rows and read the predictions against their true labels.
5. Close on the scores in `models/comparison.md` matching what was just demonstrated.
