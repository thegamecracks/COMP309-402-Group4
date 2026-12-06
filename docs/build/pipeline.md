# Pipeline

The stage contract for turning `data/raw/` into a served prediction. Stages follow the rubric
order, so a missing stage is a missing graded component rather than a style preference.

The model path itself is one `sklearn.pipeline.Pipeline`: cleaning, encoding, and the estimator
are steps of the same fitted object, not code spread across stages. Stages 2–4 prepare and
inspect data, stage 5 fits the Pipeline, and stages 6–7 only call it. The professor strongly
recommended this shape, and it is what keeps the evaluation and the API on the same transforms.

```
data/raw/Traffic_Collisions_Open_Data_*.csv.gz   read-only, committed (see dataset.md)
  → 1 explore     figures/ + docs/data/exploration.md
  → 2 clean       data/processed/clean.csv.gz + clean_stats.json   deterministic; inspection only
  → 3 features    data/processed/features.*    deterministic; inspection only
  → 4 split       data/processed/train.* , data/processed/test.*   locked before any fit
  → 5 train       Pipeline fit on train.* → models/<name>.pkl + models/metrics.json
  → 6 evaluate    test.* through the fitted Pipeline → figures/confusion-*.png ,
                  figures/roc-*.png , models/comparison.md
  → 7 serve       comp309.api loads models/best.pkl (api.md)
```

Stages 2–3 write snapshots for exploration and the feature-selection evidence; stage
4 splits the feature frame. Stages 5–6 read only `train.*` and `test.*`, so no learned statistic
is fitted before the split. Each stage creates the directories it writes to, and each is runnable
on its own from the committed snapshot.

## One `sklearn.pipeline.Pipeline`

Every candidate is a single `Pipeline` from a feature row to a probability. No stage, notebook,
figure script, or API handler applies a transform outside it.

- **Steps.** `clean` for the per-row work that must also happen at prediction time (coercing
  dtypes, normalising sentinel spellings), `encode` for a `ColumnTransformer` of one-hot
  categoricals and scaled numerics, and the estimator last. Imbalance is the estimator's
  `class_weight`, not a resampler outside the pipeline.
- **Transformers are importable classes.** Custom steps subclass `BaseEstimator` and
  `TransformerMixin` and live in `comp309.predictor` (e.g. a `transformers.py` module beside
  `model.py`), never in a stage module or a notebook. Stages 2–3 reuse the stateless transformers
  the Pipeline also carries; pickle stores a class by reference, so a class defined in `stages/`
  or `__main__` cannot be unpickled by the API.
- **Notebooks are submitted evidence, not code.** `notebooks/` ships with the source
  (`../submission.md`), so its output is enough for the exploratory figures. Anything whose number
  reaches an iteration answer or `models/` lives in a stage module instead, and a transform
  written in a notebook cannot be pickled with the Pipeline.
- **Only stateless steps run before the split.** Row exclusion and label derivation (ADR 0001)
  define the training set in stage 2; feature derivation writes `features.*` in stage 3. A
  transformer used there must be stateless. Anything that learns a statistic — imputer, encoder,
  scaler — is fitted in stage 5, after stage 4 has written `train.*` and `test.*`. A served row is
  already a kept row, so the API validates it rather than dropping it.
- **Fit on train only.** `pipeline.fit(X_train, y_train)`, then `predict`/`predict_proba` on the
  test frame. Nothing is fitted on `train.*` plus `test.*`, and no stage calls `fit_transform` on
  the full frame.
- **Tuning searches the pipeline.** `GridSearchCV`/`RandomizedSearchCV` over the `Pipeline`, so
  each fold refits preprocessing on its own training part; no hand-transformed matrix goes into a
  search.
- **One object scores and serves.** Stage 6 scores the pickled bundle's pipeline rather than
  retraining, and the API calls the same object. If a number in `models/` and a response from
  `POST /predict` disagree for the same row, something bypassed the pipeline.
- **Stable step names.** `pipeline.named_steps` names (`clean`, `encode`, `model`) are what the
  docs, an iteration answer, and `metrics.json` cite, so a step can be discussed without a code
  listing.

## Layout

- `packages/predictor/src/comp309/predictor/stages/` — one module per stage, one stage per
  module. The order lives in the registry in `stages/__init__.py`; read it rather than a list
  kept here, and add a stage by adding a module and its registry entry.
- `packages/predictor/src/comp309/predictor/cli.py` — the `comp309-predictor` entry point:

  ```sh
  uv run comp309-predictor            # list the registered stages in order
  uv run comp309-predictor <stage>    # run one stage
  uv run comp309-predictor --all      # run the chain in registry order
  ```
- `scripts/` — standalone entry points outside every package (`scripts/verify_adr_0001.py`).
- `data/raw/`, `data/processed/`, `models/`, `figures/` — artifacts at the repository root,
  addressed relative to the working directory, so every stage runs from the root. `data/raw/` is
  committed, and so is `models/` while the submission archive stays under Luminate's 100 MB cap
  (`../submission.md`); if it has to be ignored, `uv run comp309-predictor --all` rebuilds it
  before the demo (C4). `data/processed/` and
  `figures/` are ignored, and the figures an iteration shows come from a fresh run (C5).

## Conventions

- Fixed `random_state` on every split and model; record the value next to the scores.
- The test set is locked the moment stage 4 writes it. Touch it in stage 6 only, and only for
  final scoring — no tuning against it.
- Stage 5 fits the Pipeline on `train.*` and pickles one `ModelBundle` per candidate plus
  `metrics.json`; stage 6 reads those bundles' pipelines rather than retraining, so the numbers an
  iteration shows and the API's model cannot diverge.
- The artifact is a `ModelBundle` (`comp309.predictor.model`): the fitted `Pipeline`, the required
  features in training order, the accepted values per categorical feature, the trained bounds per
  numeric feature, and the training nodes the client snaps a click to. Stage 5 assembles it from the fitted pipeline and the training matrix, so
  the validation data is derived from the model rather than kept in a file beside it. The winner
  is copied to `models/best.pkl`.
- Preprocessing that must travel with the model (encoders, scaler, imputer) lives inside the
  bundle's `Pipeline` and is pickled with it, so the API never reimplements the transforms. The
  section above is the rule, not a suggestion: a stage that cleans with pandas and hands a matrix
  to the estimator has bypassed the pipeline.
- Every transformer gets a test that fits it on a training frame and transforms a held-out frame,
  and the pipeline gets a pickle round-trip test: the same row must score identically before and
  after unpickling.
- Every artifact path above is the single source of truth for where a thing lives; docs and code
  point at these paths rather than describing them again.
