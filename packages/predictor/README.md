# comp309-predictor

The package for handling model generation, analysis, and predictions.

## Setup

```sh
uv run comp309-predictor
```

Stages live in `src/comp309/predictor/stages/`, one module each, and run in the order the registry
in `stages/__init__.py` gives them. Run from the repository root, where `data/processed/`,
`models/` and `figures/` live; `docs/build/pipeline.md` has the contract.

Your IDE / language server may not handle uv monorepos correctly.
If this is the case, try opening this folder in your IDE instead
of the repository root.
