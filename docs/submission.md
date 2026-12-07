# Submission and demo

No report and no deck. The final submission is the source code and the notebooks, and the class
demo on 2026-12-17 is ungraded.

## What gets submitted

- **One archive of `main`**, produced with `git archive`, carrying the source code and the
  notebooks.
- **Uploaded to Luminate** by 2026-12-17. The peer review tied to the submission is due the same
  day, so the archive is due then too.
- **Notebooks are included**, and their output is what shows the exploratory figures: `figures/`
  and `data/processed/` are gitignored, so they are rebuilt by the stages rather than shipped. The
  stage is still the record every number traces to; the notebook renders the same definitions.
- **Size cap:** Luminate rejects uploads over 100 MB. `data/raw/` stays in the archive while the
  result fits, and `models/` is committed only while it fits too (`build/layout.md`).
- **Filename:** `Traffic_Collisions_Group4_Section402_COMP309Project.zip`, per the answer recorded
  in `brief/assignment.md`.

Pre-flight:

```sh
git switch main && git status --short          # nothing uncommitted
uv run comp309-predictor --all                 # artifacts rebuild from the snapshot
bun install && bun run --filter comp309-frontend build   # the client the API serves
git archive --format=zip --output=Traffic_Collisions_Group4_Section402_COMP309Project.zip main
du -h Traffic_Collisions_Group4_Section402_COMP309Project.zip   # under 100 MB
unzip -l Traffic_Collisions_Group4_Section402_COMP309Project.zip
```

The archive must unzip into a checkout that runs: `uv sync`, `bun install` and
`bun run --filter comp309-frontend build` for the client, `uv run comp309-predictor --all` if
`models/` is not in the archive, then `uv run comp309-api`. If the size check fails, `models/` is
the first thing to leave git — it is rebuilt by the pipeline — and `data/raw/` the last, because
the verifiers re-derive the ADR figures from it.

## Class demo (2026-12-17)

The demo is not graded. It exists so other students can see how the project works, so it explains
the pipeline and the API rather than pitching a result. No slides.

1. What the dataset is and what the label means (`data/dataset.md` §3.2).
2. The pipeline from `data/raw/` to a pickled `Pipeline` (`build/pipeline.md`), with one stage run
   live.
3. The API: `GET /health`, one row through the client, a raw replay with `curl`, then a handful of
   held-out rows read against their true labels (`build/api.md`).
4. The scores in `models/comparison.md`, and which model was kept and why.
5. The assumptions and constraints that shaped it (`brief/scope.md`, `A1`–`A5`, `C1`–`C5`).

Run it from a clean checkout during the rehearsal, with dependencies installed ahead of time, so
the live version has no surprises. If the app fails live, fall back to a recording of the same run
made during the rehearsal.

## Iteration talking points

An iteration asks what the work is and why, so answer from these rather than from memory:

| Topic                         | Answer from                                                                    |
| ----------------------------- | ------------------------------------------------------------------------------ |
| Executive summary             | `models/comparison.md`, this file                                              |
| Overview of the solution      | `build/layout.md`, `build/pipeline.md`, `build/api.md`, ADR 0002               |
| Data exploration and findings | `data/dataset.md`, `data/exploration.md`                                       |
| Feature selection             | `build/modeling.md`, ADR 0003                                                  |
| Data modelling                | `build/modeling.md`, `data/cleaning.md`, `build/pipeline.md`, `brief/scope.md` |
| Model building                | `build/modeling.md`, `models/comparison.md`, `models/`                         |

The six topics are the PDF's report sections; no document carries them now, but they are what an
iteration probes (`brief/assignment.md`).
