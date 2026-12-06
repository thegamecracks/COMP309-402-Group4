# Submission and demo

No report and no deck. The final submission is the source code and the notebooks, and the class
demo on 2026-12-17 is ungraded.

## What gets submitted

- **One archive of `main`**, produced with `git archive`, carrying the source code and the
  notebooks.
- **Uploaded to Luminate** by 2026-12-17. The peer review tied to the submission is due the same
  day, so the archive is due then too.
- **Filename:** `Traffic_Collisions_Group4_Section402_COMP309Project.zip`, per the answer recorded
  in `brief/assignment.md`.

Pre-flight:

```sh
git switch main && git status --short          # nothing uncommitted
uv run comp309-predictor --all                 # artifacts rebuild from the snapshot
git archive --format=zip --output=Traffic_Collisions_Group4_Section402_COMP309Project.zip main
unzip -l Traffic_Collisions_Group4_Section402_COMP309Project.zip
```

The archive must unzip into a checkout that runs: `uv sync`, then `uv run comp309-api`.

## Demo script

Follow `build/api.md`'s demo path. Run it from a clean checkout during the rehearsal, with
dependencies installed ahead of time, so the live version has no surprises. If the app fails live,
fall back to a recording of the same run made during the rehearsal.
