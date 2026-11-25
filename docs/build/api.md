# API and client

Deployment is 25% of the grade, so the contract below is fixed early and the feature list fills
in once `modeling.md` exists. The app shape, the response envelope, and the demo path do not
depend on which dataset we end up with.

## App

- `src/api/app.py` — Flask app; loads `models/best.pkl` **once** at startup, not per request.
- `src/api/templates/index.html` — Jinja form posting to the same endpoint.
- `src/api/static/` — CSS if needed.
- `postman/collection.json` — optional committed collection for replaying raw requests without a
  browser; not a deliverable requirement.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Jinja form with one input per feature |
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
  accepted values cannot drift from training.
- Any unexpected exception returns `500` with a message and no stack trace.

## Serialization

Stage 5 pickles each candidate; the winner is copied to `models/best.pkl`. `pickle` is
version-sensitive across scikit-learn releases, so `uv.lock` pins the version the pickle was
written with and the demo runs inside that environment.

## Client

The client is whatever ships with the app; no particular client is mandated. The Jinja form is the
baseline and is enough to earn the deployment marks, since it is served from Flask and posts real
feature values. A React or plain-JS front-end is allowed if there is time, and Postman is the bare
minimum — useful for replaying requests, not the graded artifact.

Whatever the client, the demo posts **held-out test rows** — values the model never saw — and
shows the prediction beside the row's true label.

## Demo path

1. `uv run python main.py serve`, then `GET /health`.
2. Submit one test row through the Jinja form; show the response.
3. Replay the same row with `curl` or the optional Postman collection to show the JSON contract.
4. Post a handful of test rows and read the predictions against their true labels.
5. Close on the scores in `models/comparison.md` matching what was just demonstrated.
