# Pipeline

The stage contract for turning `data/raw/` into a served decision. Stages follow the rubric
order, so a missing stage is a missing graded component rather than a style preference.

The model path itself is one `Pipeline` per candidate: cleaning, encoding, optional balancing,
and the estimator are steps of the same fitted object, not code spread across stages. Stages 2–4
prepare and inspect data, stage 5 fits the candidate matrix, and stage 6 scores every candidate.
The professor strongly recommended this shape, and it is what keeps the evaluation and the API on
the same transforms.

```
data/raw/Traffic_Collisions_Open_Data_*.csv.gz   read-only, committed (see dataset.md)
  → 1 explore     figures/ + figures/exploration_stats.json, which docs/data/exploration.md cites
  → 2 clean       data/processed/clean.csv.gz + clean_stats.json   deterministic; inspection only
  → 3 features    data/processed/features.*    deterministic; inspection only
  → 4 split       data/processed/train.* , test.* , split_stats.json   locked before any fit
  → 5 train       RandomizedSearchCV per candidate → models/<candidate>.pkl + models/metrics.json
                  (with each candidate's served cutoff, selected out of fold)
  → 6 evaluate    test.* through every bundle → figures/evaluate/<candidate>/{confusion,roc}.png ,
                  figures/evaluate/roc-<label>.png , models/comparison.md ,
                  models/manifest.json , models/evaluation.json , models/test-rows.json
  → 7 serve       comp309.predictor.serving loads the manifest and every bundle; comp309.api serves them (api.md)
```

Stages 2–3 write snapshots for exploration and the feature-selection evidence; stage 4 splits the
feature frame once. Stages 5–6 read only `train.*` and `test.*`, so no learned statistic or
synthetic sample is fitted before the split. Every candidate in stage 5 reads the same `train.*`,
and stage 6 scores every bundle on the same `test.*`. Each stage creates the directories it writes
to, and each is runnable on its own from the committed snapshot.

## One `Pipeline` per candidate

Every candidate is a single `Pipeline` from a feature row to a probability. With a sampler it is
`imblearn.pipeline.Pipeline`; without one, scikit-learn's `Pipeline` has the same shape. No stage,
notebook, figure script, or API handler applies a transform outside it.

- **Steps.** `clean` for the per-row work that must also happen at prediction time (coercing
  dtypes, normalising sentinel spellings), `encode` for a `ColumnTransformer` of categoricals and
  scaled numerics, `balance` for a sampler (`SMOTE`, `ADASYN`, or `passthrough`), and `model` for
  the estimator. `balance` is `passthrough` for the `weighted` and `none` tiers; the tier is the
  recorded factor, and the step name says what the pipeline does. The sampler fits on the training rows of each fit and is inert at predict time.
- **The matrix.** Stage 5 fits a balance tier per candidate: `{SMOTE, ADASYN, weighted, none} ×
  {logistic regression, decision tree}`, for `VRU` and `BICYCLE`, plus the one-hot half of the
  encoding ablation. ADR 0008 records the matrix; ADR 0007 made every candidate served rather than
  report-only. Weights never pair with a sampler, and the schema enforces that rather than the
  candidate list.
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
  scaler — is fitted in stage 5, after stage 4 has written `train.*` and `test.*`. A sampler is
  fitted in stage 5 too, on training rows only. A served row is already a kept row, so the API
  validates it rather than dropping it.
- **Fit on train only.** `pipeline.fit(X_train, y_train)`, then `predict`/`predict_proba` on the
  test frame. Nothing is fitted on `train.*` plus `test.*`, no stage calls `fit_transform` on the
  full frame, and a sampler never sees a test row.
- **Tuning searches the pipeline.** `RandomizedSearchCV`/`GridSearchCV` over the `Pipeline` with
  `StratifiedKFold`, so each fold refits preprocessing and resampling on its own training part; no
  hand-transformed matrix goes into a search.
- **One object scores and serves.** Stage 6 scores each pickled bundle's pipeline rather than
  retraining, and the API calls the same objects. If a number in `models/` and a response from
  `POST /api/decisions` disagree for the same row, something bypassed the pipeline.
- **Stable step names.** `pipeline.named_steps` names (`clean`, `encode`, `balance`, `model`) are
  what the docs, an iteration answer, and `metrics.json` cite, so a step can be discussed without a
  code listing.

## Layout

- `packages/predictor/src/comp309/predictor/stages/` — one module per stage, one stage per
  module. The order lives in the registry in `stages/__init__.py`; read it rather than a list
  kept here, and add a stage by adding a module and its registry entry.
- `packages/predictor/src/comp309/predictor/artifacts.py` — the artifact contract: the three
  roots, every artifact's file name beside the root it is joined to, the `Artifact` base every
  document inherits, and the deterministic writer.
- `packages/predictor/src/comp309/predictor/columns.py` — the dataset's column names: the
  cleaned file's schema, the five model inputs, and the row key stage 4 joins on.
- `packages/predictor/src/comp309/predictor/data.py` — where the committed snapshot is and how a
  stage loads it, resolved from the working directory rather than from the module's location.
- `packages/predictor/src/comp309/predictor/label.py` — ADR 0001's exclusion rule and label
  derivation, written once because stage 1 computes its rates on the frame stage 2 writes.
- `packages/predictor/src/comp309/predictor/transformers.py` — the stateless steps the stages and
  the fitted `Pipeline` share (`CollisionCleaner`, `CyclicTimeEncoder`). Nothing here learns a
  statistic: imputing, encoding, and scaling are fitted in stage 5, after the split.
- `packages/predictor/src/comp309/predictor/model.py` — the artifact the stages write and the API
  loads: `ModelBundle` (the fitted `Pipeline` plus the features, categories, bounds, and nodes it
  was fitted on) and the `Node` and `Bounds` types it carries.
- `packages/predictor/src/comp309/predictor/execution.py` — the worker and thread limits stages
  5 and 6 run under, and the `pinned()` context that applies both halves of the pin.
- `packages/predictor/src/comp309/predictor/figures.py` — the figure style stages 1 and 6 share,
  so an exploration figure and an evaluation figure cannot be told apart by their styling.
- `packages/predictor/src/comp309/predictor/report.py` — stage 6's renderers and markdown,
  beside `figures.py`; `evaluation.py` holds the schema, metrics, and bootstrap the report
  reads, so the API imports the wire schema without loading matplotlib.
- `packages/predictor/src/comp309/predictor/lock.py` — the split lock document
  (`SplitStats`), the partition names, and the one verification stages 4–6 call; a failure
  names the stage that rebuilds the lock.
- `packages/predictor/src/comp309/predictor/metrics.py` — the `metrics.json` document stage 5
  publishes and stage 6 reads: each candidate's factors, tuning evidence, validation scores, and
  served cutoff, the run they were fitted under, and the checks that keep the two consistent.
- `packages/predictor/src/comp309/predictor/threshold.py` — the served-cutoff rule stage 5 applies:
  the F1 scan over out-of-fold probabilities, with a tie broken toward the lower cutoff, and the
  score a cutoff reports.
- `packages/predictor/src/comp309/predictor/rows.py` — the sample of the locked test partition
  the client offers as held-out rows: the `SampleRow` and `TestRows` documents stage 6 writes to
  `models/test-rows.json`, the stratified draw, and the reader the registry loads it through. The
  rows travel beside the manifest because `data/processed/` is not shipped (`api.md` §Rows).
- `packages/predictor/src/comp309/predictor/serving.py` — stage 7's half of the predictor: it
  turns a `models/` directory into a `Registry` of `ServedModel`s and refuses one that is not
  servable, so the API imports a loader rather than owning one (§Conventions).
- `packages/predictor/src/comp309/predictor/cli.py` — the `comp309-predictor` entry point:

  ```sh
  uv run comp309-predictor            # list the registered stages in order
  uv run comp309-predictor <stage>    # run one stage
  uv run comp309-predictor --all      # run the chain in registry order
  ```
- `scripts/` — standalone entry points outside every package: `scripts/verify_adr_0001.py` and
  `scripts/verify_adr_0003.py` re-derive their ADR's figures from `data/raw/`, and
  `scripts/measure_snap_threshold.py` reproduces `modeling.md`'s map snap threshold table from
  `data/processed/train.*`.
- `data/raw/`, `data/processed/`, `models/`, `figures/` — artifacts at the repository root,
  addressed relative to the working directory, so every stage runs from the root. `data/raw/` is
  committed, and so is `models/` while the submission archive stays under Luminate's 100 MB cap
  (`../submission.md`); if it has to be ignored, `uv run comp309-predictor --all` rebuilds it
  before the demo (C4). `data/processed/` holds `clean.*`, `features.*`, `train.*`, `test.*`, and
  `split_stats.json`; `models/` holds one bundle per candidate plus `metrics.json`,
  `comparison.md`, `manifest.json`, `evaluation.json`, and `test-rows.json`. `data/processed/` and
  `figures/` are ignored, and the figures an iteration shows come from a fresh run (C5).

## Conventions

- Fixed `random_state` on every split and model; record the value next to the scores, together
  with the worker and thread counts they were measured under. Stage 5 fits the candidates on one
  process per core with one linear-algebra thread each, and `metrics.json`'s `execution` block is
  what makes two runs comparable ([ADR 0006](../adr/0006-fitted-artifacts-are-not-byte-stable.md)).
  The data artifacts stages 1–4 write are byte-identical on a rerun; the fitted artifacts under
  `models/` are only deterministic.
- The test set is locked the moment stage 4 writes it. Touch it in stage 6 only, and only for
  final scoring — no tuning against it. The served cutoff is no exception: stage 5 selects it from
  out-of-fold predictions on `train.*` and records it in `metrics.json`, and stage 6 only measures
  the cutoff it was handed (`../adr/0010-tune-the-served-threshold.md`). Selecting a cutoff in
  stage 6 would make the locked partition a tuning set and the reported precision and recall a
  maximum over cutoffs rather than a measurement.
- Stage 5 fits each candidate's Pipeline on `train.*` and pickles one `ModelBundle` per candidate
  plus `metrics.json`; stage 6 reads those bundles' pipelines rather than retraining, so the
  numbers an iteration shows and the API's models cannot diverge.
- The artifact is a `ModelBundle` (`comp309.predictor.model`): the fitted `Pipeline`, the required
  features in training order, the accepted values per categorical feature, the trained bounds per
  numeric feature, and the training nodes the client snaps a click to. Stage 5 assembles it from the fitted pipeline and the training matrix, so
  the validation data is derived from the model rather than kept in a file beside it. Every
  candidate plus the manifest is served, and none of them is the default
  ([ADR 0007](../adr/0007-serve-every-candidate.md)). The cutoff is not part of the bundle: it is a
  per-candidate measurement, so it travels in `metrics.json` and reaches the API through the
  manifest.
- Serving loads through the predictor. `comp309.predictor.serving.load_registry` is the one
  definition of a servable directory: the manifest names a bundle per candidate, no pickle nothing
  names sits beside them, every bundle was fitted on the same matrix, and the row sample describes
  the split the manifest's scores were measured on. A `ServedModel` pairs a manifest
  row with its bundle and is what answers a request, and `validate_row` is the one place the
  accepted values are applied. The API holds no loader and no transform of its own.
- Stage 6 writes the served artifacts and no third copy of a winner. `models/evaluation.json` is
  its own record of every candidate — the encoding ablation included, with confusion counts,
  bootstrap intervals, degenerate pairs, and feature importances — and `models/manifest.json` is the
  served subset derived from it in the shape `api.md` fixes. `models/test-rows.json` carries the
  sample of the split those scores describe, drawn with the split's own seed so a rerun rewrites it
  identically. A winner is named in `comparison.md` from the measured table rather than copied to a
  pickle.
- Preprocessing that must travel with the model (encoders, scaler, imputer, sampler) lives inside
  the bundle's `Pipeline` and is pickled with it, so the API never reimplements the transforms. The
  section above is the rule, not a suggestion: a stage that cleans with pandas and hands a matrix
  to the estimator has bypassed the pipeline.
- Stage 6 records the tree's feature importances and the linear model's coefficients from the
  fitted bundles, so the feature-selection review reads them rather than retraining.
- Every transformer gets a test that fits it on a training frame and transforms a held-out frame,
  and the pipeline gets a pickle round-trip test: the same row must score identically before and
  after unpickling.
- Every artifact path above is the single source of truth for where a thing lives; docs and code
  point at these paths rather than describing them again.
- A fact two stages need lives in the module that owns it — `artifacts`, `columns`, `execution`,
  or the document module that records it (`lock`, `metrics`, `evaluation`) — never in another
  stage. Stages import downward only, because a stage's identity is its order in the chain and an
  import between two stages would turn that order into the import graph. `tests/test_stages.py`
  fails on a stage module that imports a stage.
- A stage's entry point takes the roots it reads and writes, keyword-only and defaulting to the
  constants in `comp309.predictor.artifacts`. The CLI calls every stage with no arguments; a test
  passes a temporary directory. The argument is the seam — patching a module constant is not.
- Stages report through a module logger, `log = logging.getLogger(__name__)`, at `INFO`, and at
  `DEBUG` for the detail behind a number. The CLI calls
  `setup_logging(root_level=logging.INFO, project_level=logging.DEBUG)` once, so a stage's detail
  reaches the terminal while a dependency is held to its `INFO` lines; the two levels are separate
  settings, not one verbosity. Output meant for a person rather than a log — the stage list — goes
  through `from comp309.lib.logging import console`, not `print`.
