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
  result fits, and `models/` is committed only while it fits too (`build/layout.md`). The matrix is
  seventeen bundles, so check the size after stage 6; the largest bundles are the first to leave,
  and `uv run comp309-predictor --all` rebuilds them. `models/test-rows.json` stays: without it the
  app refuses to start, because the client's rows and the manifest are one served directory.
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
`models/` is not in the archive, then `uv run comp309-api`. If the size check fails, drop the
largest bundles from git first — `uv run comp309-predictor --all` rebuilds them — then `models/`
entirely, and `data/raw/` last, because the verifiers re-derive the ADR figures from it.

## Class demo (2026-12-17)

The demo is not graded. It exists so other students can see how the project works, so it explains
the pipeline and the API rather than pitching a result. No slides.

1. What the dataset is and what the label means (`data/dataset.md` §3.2).
2. The pipeline from `data/raw/` to a pickled `Pipeline` (`build/pipeline.md`), with one stage run
   live.
3. The API: `GET /api/health`, `GET /api/models`, then held-out rows read against their true
   labels — a row clicked in the client's drawer, a second candidate's row from the same batch, the
   marks where the matrix agrees with the row, and a raw replay with `curl` (`build/api.md`).
4. The scores in `models/comparison.md`, which candidate is recommended for each label, and why
   (ADR 0007), including the cutoff each one serves at and what a stricter precision policy would
   cost (ADR 0010).
5. The assumptions and constraints that shaped it (`brief/scope.md`, `A1`–`A6`, `C1`–`C5`).

Run it from a clean checkout during the rehearsal, with dependencies installed ahead of time, so
the live version has no surprises. If the app fails live, fall back to a recording of the same run
made during the rehearsal.

## Iteration talking points

An iteration asks what the work is and why, so answer from these rather than from memory:

| Topic                         | Answer from                                                                              |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| Executive summary             | `models/comparison.md`, this file                                                        |
| Overview of the solution      | `build/layout.md`, `build/pipeline.md`, `build/api.md`, ADR 0002                         |
| Data exploration and findings | `data/dataset.md`, `data/exploration.md`                                                 |
| Feature selection             | `build/modeling.md`, ADR 0003                                                            |
| Data modelling                | `build/modeling.md`, `data/cleaning.md`, `build/pipeline.md`, `brief/scope.md`, ADR 0004 |
| Model building                | `build/modeling.md`, `models/comparison.md`, `models/`, ADR 0004                         |

The six topics are the PDF's report sections; no document carries them now, but they are what an
iteration probes (`brief/assignment.md`).

### Rehearsal questions

Reading the sources is not the same as being able to answer without them. These are the
questions the decisions above invite, with the answer to give and the page the numbers live on.

Several tokens in these answers are group shorthand rather than words a listener knows, and each
one has to be said in plain language: `A1`–`A5` are our assumptions, `C1`–`C5` our constraints
(`brief/scope.md`), and `ADR 000x` is a decision note (`adr/README.md`). "ADR 0001" is the dataset
decision: which dataset we picked, what the label means, and which rows can carry it.

The counts are deliberately not repeated here: `dataset.md` §3.2 and `cleaning.md` own them, and
a copy in a third place is how contradictions start.

| If asked                                  | Say                                                                                                                                                                                                                                                                                                                                                | Evidence                                                                                    |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| What is the dataset decision?             | The note we wrote when picking the data. It says which dataset we use, that the label is whether a collision involved a cyclist or pedestrian, and which rows can carry that label.                                                                                                                                                                | `adr/0001-dataset-selection.md`                                                             |
| Why is the frame this size?               | Three exclusions in the dataset decision: blank participant flags, `N/R` flags, and rows with no location. They overlap, so the total is less than their sum.                                                                                                                                                                                      | `data/dataset.md` §3.2                                                                      |
| Why drop `N/R` rather than keep it?       | It is not missing at random. Those rows have a visibly different injury rate from the rest, so folding them into the negative class would bias the label.                                                                                                                                                                                          | `data/exploration.md`, `exploration_stats.json`                                             |
| Why does no outcome field survive?        | Because they are all recorded after the collision: injury, fatalities, fail to remain, property damage. A model using them would be reading the outcome it is meant to predict, and they were our rejected label candidates.                                                                                                                       | `brief/scope.md` A3, `data/cleaning.md`                                                     |
| Why coordinates, not neighbourhoods?      | The API cannot enumerate 158 categories, and a map click is a point. TPS offsets the coordinates to road intersections, which is finer than a neighbourhood anyway.                                                                                                                                                                                | `adr/0003-coordinate-features.md`                                                           |
| Why two correlation methods?              | `corr()` answers the numeric columns. With 24 hour levels and 7 day levels, correlation between dummy columns is bounded far below 1, so Cramér's V answers the categorical half.                                                                                                                                                                  | `data/exploration.md`                                                                       |
| Why one `Pipeline`?                       | So the API applies exactly the transforms the model was fitted with. With a sampler it is imbalanced-learn's Pipeline, so resampling happens on training rows only; preprocessing outside it means two implementations that can disagree, and pickle needs the step to be an importable class.                                                     | `build/pipeline.md`                                                                         |
| Why stratified, not temporal?             | The course recommends it, and a temporal split would put the pandemic years on one side, so a score gap could be a year effect. The split keeps the 4.57% VRU rate in both parts.                                                                                                                                                                  | `adr/0004-stratified-split-and-model-matrix.md`                                             |
| Why SMOTE and ADASYN?                     | They are two of four balance tiers: resampling, reweighting, or neither. The sampler lives inside the pipeline and only sees training rows, so the test set stays at the real class balance and every candidate is scored on the same rows.                                                                                                        | `build/modeling.md`, `adr/0008-balance-tiers-instead-of-a-weights-axis.md`                  |
| Why so many models?                       | Four balance tiers across two algorithms for each of the two labels, plus the encoding ablation. The API serves all of them so the demo can show where they agree and disagree.                                                                                                                                                                    | `models/comparison.md`, `adr/0008-balance-tiers-instead-of-a-weights-axis.md`               |
| Why is the cutoff not 0.5?                | Because 0.5 is a library default, not a decision. Each candidate's cutoff is chosen on out-of-fold training rows to maximize F1, which lands between 0.038 and 0.808: the unweighted fits sit far below 0.5, the trees well above it, and at 0.5 five of the seventeen candidates served nothing at all. The test set is never used to choose one. | `adr/0010-tune-the-served-threshold.md`, `build/modeling.md` §Served decision threshold     |
| Why must a rerun produce identical bytes? | Because a figure an iteration cites has to come from a script, and a file that changes between runs cannot be cited. The stages that write data hold that byte for byte; stage 5's fitted bundles hold it for their scores and their candidate ranking only, because parallel workers reduce floating-point sums in a different order.             | `brief/scope.md` C5, `data/cleaning.md`, `adr/0006-fitted-artifacts-are-not-byte-stable.md` |
| Why is the year axis categorical?         | seaborn's `barplot` places numeric x at categorical positions while `lineplot` sets a numeric axis, which stacked every tick label at the left edge. Strings make both plots agree.                                                                                                                                                                | `notebooks/01_exploration.ipynb`                                                            |

The modelling half of these questions arrives with #10 and #32, which write `build/modeling.md`
and the candidate matrix; until then the direction is the coordinate decision's five features,
with the encoding still to land.
