# Pipeline

The stage contract for turning `data/raw/` into a served prediction. Stages follow the rubric
order, so a missing stage is a missing graded component rather than a style preference.

```
data/raw/Traffic_Collisions_Open_Data_*.csv.gz   read-only, committed (see dataset.md)
  → 1 explore     figures/ + docs/data/exploration.md
  → 2 clean       data/processed/clean.*
  → 3 features    data/processed/features.* + the feature spec
  → 4 split       data/processed/train.* , data/processed/test.*
  → 5 train       models/<name>.pkl + models/metrics.json
  → 6 evaluate    figures/confusion-*.png , figures/roc-*.png , models/comparison.md
  → 7 serve       src/api/app.py loads models/best.pkl (api.md)
```

Each stage creates the directories it writes to, and each is runnable on its own from the
committed snapshot.

## Layout

- `src/steps/NN_verb.py` — one module per stage, named by number and verb (`02_clean.py`).
  Numbering makes the order visible and keeps diffs local to one stage.
- `main.py` — orchestrator; runs a single stage by name or the whole chain in order.
- `notebooks/` — exploration scratch space. Notebooks may be messy and may be deleted; anything
  whose number reaches the deck or an artifact gets promoted into a stage module (C5).
- `data/raw/`, `data/processed/`, `models/`, `figures/` — artifacts, gitignored except
  `data/raw/` and the small files the deck cites.

## Conventions

- Fixed `random_state` on every split and model; record the value next to the scores.
- The test set is locked the moment stage 4 writes it. Touch it in stage 6 only, and only for
  final scoring — no tuning against it.
- Stage 5 writes one pickle per candidate model plus `metrics.json`; stage 6 reads those files
  rather than retraining, so the deck's numbers and the API's model cannot diverge.
- Preprocessing that must travel with the model (encoders, scaler, imputer) lives inside a
  scikit-learn `Pipeline` and is pickled with it, so the API never reimplements the transforms.
- Every artifact path above is the single source of truth for where a thing lives; docs and code
  point at these paths rather than describing them again.
