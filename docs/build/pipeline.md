# Pipeline

The stage contract for turning `data/raw/` into a served prediction. Stages follow the rubric
order, so a missing stage is a missing graded component rather than a style preference.

```
data/raw/Traffic_Collisions_Open_Data_*.csv.gz   read-only, committed (see dataset.md)
  → 1 explore     figures/ + docs/data/exploration.md
  → 2 clean       data/processed/clean.*
  → 3 features    data/processed/features.*
  → 4 split       data/processed/train.* , data/processed/test.*
  → 5 train       models/<name>.pkl + models/metrics.json
  → 6 evaluate    figures/confusion-*.png , figures/roc-*.png , models/comparison.md
  → 7 serve       comp309.api loads models/best.pkl (api.md)
```

Each stage creates the directories it writes to, and each is runnable on its own from the
committed snapshot.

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
  addressed relative to the working directory, so every stage runs from the root. `data/raw/` and
  `models/` are committed so the demo runs from the committed checkout (C4); `data/processed/` and `figures/` are
  ignored, and the deck's figures come from a fresh run (C5).
- `notebooks/` — exploration scratch space. Notebooks may be messy and may be deleted; anything
  whose number reaches the deck or an artifact gets promoted into a stage module (C5).

## Conventions

- Fixed `random_state` on every split and model; record the value next to the scores.
- The test set is locked the moment stage 4 writes it. Touch it in stage 6 only, and only for
  final scoring — no tuning against it.
- Stage 5 pickles one `ModelBundle` per candidate plus `metrics.json`; stage 6 reads those
  bundles' pipelines rather than retraining, so the deck's numbers and the API's model cannot
  diverge.
- The artifact is a `ModelBundle` (`comp309.predictor.model`): the fitted `Pipeline`, the required
  features in training order, the accepted values per categorical feature, the trained bounds per
  numeric feature, and the training nodes the client snaps a click to. Stage 5 assembles it from the fitted pipeline and the training matrix, so
  the validation data is derived from the model rather than kept in a file beside it. The winner
  is copied to `models/best.pkl`.
- Preprocessing that must travel with the model (encoders, scaler, imputer) lives inside the
  bundle's `Pipeline` and is pickled with it, so the API never reimplements the transforms.
- Every artifact path above is the single source of truth for where a thing lives; docs and code
  point at these paths rather than describing them again.
