# FastAPI instead of Flask

**Status: accepted 2026-12-09. Supersedes the framework named in ADR 0002; that record's package
layout stands. Revised 2026-12-09:** the server now keeps uvicorn's default port, `8000`, instead
of binding `5000`.

The brief names Flask, and deployment is the heaviest graded item (25%, `../brief/assignment.md`),
so the framework is not a detail to swap quietly. We serve the model from FastAPI anyway: the wire
contract in `../build/api.md` is already a set of typed request and response shapes, and FastAPI
derives the validation, the JSON Schema behind `GET /api/models?schemas=1`, and the OpenAPI document
from those shapes, instead of each route hand-checking a dict and the doc restating it. The routes
stay synchronous, because `predict_proba` is CPU-bound and an `async def` route would block the
event loop for every other request; what changes is where a shape is written — once, in the app's
models, rather than once per handler.

## Considered options

- **Flask, as the brief words it.** Dropped: every endpoint would hand-validate the feature object
  and hand-build `{"errors": ...}`, and the input schema the client reads would be a second
  description beside the code, free to drift from it. The rubric's wording is answered at each
  iteration rather than pretended away — see Consequences.
- **Flask with `flask-smorest` or `Flask-Pydantic`.** Dropped: a schema layer bolted onto a
  framework that has no request model to begin with, so the typed shapes and the handlers still
  live in two places, and async support stays an add-on.
- **Django REST Framework.** Dropped: an ORM, a settings module, and an app registry for one file
  of routes, when C4 rules out a database and the service stores nothing.
- **FastAPI.** Chosen: request and response models are the contract, OpenAPI and the interactive
  page fall out of them, and the server is ASGI so the same app can be served by `uvicorn` here
  and by anything else later.

## Consequences

- **The rubric's "Flask API" row is met by an equivalent ASGI service.** Deployment is graded on a
  pickled model served over HTTP and exercised from a client on held-out rows, and none of that
  depends on the framework. `../brief/scope.md` says FastAPI outright, and the iteration answer
  names this record when asked why not Flask.
- **Validation errors are `400`, not FastAPI's default `422`.** The client parses
  `{"errors": {"<field>": "<reason>"}}`, so the app installs a handler that reshapes FastAPI's own
  request errors into that envelope; a body that is not JSON therefore fails the same way a value
  outside the trained bounds does.
- **Routes are `def`, not `async def`.** FastAPI runs a plain `def` route in its threadpool, which
  is the right home for a scikit-learn call.
- **The port is uvicorn's default.** `comp309-api` binds `127.0.0.1:8000` by leaving host and port
  unset, so the client's dev proxy and its `PUBLIC_API_URL` override keep pointing where they
  already did (`../../packages/frontend/README.md`). **Revised 2026-12-09:** the first version
  bound `127.0.0.1:5000` to sit beside Flask's own default; with Flask gone there is nothing to
  sit beside, so the framework's default is the one to keep.
- **`../build/api.md` stays the written contract.** `/api/openapi.json` and `/api/docs` are generated and
  convenient for `curl` and Postman, but the endpoint table, the envelopes, and the demo path are
  prose a reader can diff in review, so a change lands in both and this doc is the one reviewed.
- **The dependency list moves.** `flask` leaves `packages/api/pyproject.toml`; `fastapi[standard]`,
  which brings `uvicorn` (the ASGI server it runs on), `pydantic`, `pydantic-settings` for the bind
  address, `httpx2` for the app's tests, and `rich` for the CLI's startup output arrive. The last
  four are named in the file even where `fastapi[standard]` already pulls them in, because the app
  and its tests import them directly; `uv.lock` is the record of the versions the pickles are
  served with.
- **ADR 0002's reasoning is untouched.** The API half still has almost no dependency in common with
  pandas and scikit-learn, which is what justified the second package; only the framework named in
  its prose changed.
