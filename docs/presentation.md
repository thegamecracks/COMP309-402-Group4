# Report and presentation

Two artifacts, per the answers recorded in `brief/assignment.md`:

- The **Word report** is the detailed document and carries the six required report sections under
  their exact headings. It is what the Report (10%) item is graded on.
- The **PowerPoint deck** is a summary of that report, delivered live, and is where the demo
  happens. It is what the Presentation (10%) item is graded on.

The deck therefore restates each section in one or two slides instead of reproducing it: anything
asserted on a slide must be argued at length in the report, and both draw their numbers from the
same committed scripts (C5). Neither is written before the numbers exist — sections 1 and 2 are
written last (G5 in `schedule.md`).

## Report sections (Word, detailed)

The six headings the report must carry, in this order. The first two are written last.

| Section (required heading) | What it has to argue | Source |
| --- | --- | --- |
| 1. Executive summary | Problem, solution in one line, the headline finding with its number | all of the below |
| 2. Overview of the solution | Architecture `data/` → stages → one sklearn `Pipeline` → pickle → Flask → client, and the technologies | `build/layout.md`, `build/pipeline.md`, `build/api.md`, ADR 0002 |
| 3. Data exploration and findings | Field descriptions, types, ranges and values; means and correlations; missing-data analysis; graphs; tools and libraries | `data/dataset.md`, `data/exploration.md` |
| 4. Feature selection | The encodings tried, each combination's result, and the one kept | `build/modeling.md`, ADR 0003 |
| 5. Data modelling | Cleaning decisions with the count each one changed, encoding and imbalance strategy, the `Pipeline` steps that implement them, assumptions and constraints | `build/modeling.md`, `build/pipeline.md`, `brief/scope.md` |
| 6. Model building | Train/test protocol, algorithms tested, confusion matrices, ROC curves, scores, recommended model | `build/modeling.md`, `models/` |

Figures are the files under `figures/`, inserted as files rather than pasted as screenshots.
Assumptions and constraints are cited as tokens (A1–A5, C1–C5 in `brief/scope.md`) so the grader
can map each claim back to the statement it rests on.

## Deck slides (PowerPoint, summarized)

| Slides | Section it summarizes | Evidence it must show |
| --- | --- | --- |
| 1–3 | Executive summary | Problem, solution in one line, the headline finding with its number |
| 4–5 | Overview of the solution | Architecture diagram, and the technologies (uv workspaces, scikit-learn `Pipeline`, Flask, Bun/Solid) |
| 6–10 | Data exploration and findings | Field table, missingness chart, correlation heatmap, two or three distribution plots; tools named |
| 11–12 | Feature selection | The spatial encodings tried and their scores, ending on the one we kept |
| 13–14 | Data modelling | Cleaning decisions with the count each one changed, encoding and imbalance strategy, the `Pipeline` steps, assumptions and constraints cited as A#/C# |
| 15–17 | Model building | Train/test protocol, algorithms tested, confusion matrices, ROC curves, comparison table, recommended model |
| 18–19 | Demo | What the audience is about to watch, then results of the live run |
| 20 | Close | Limitations (including that a click between intersections is an interpolation), next steps, references |

## Rules for both artifacts

- Every number traces to a file under `models/` or `figures/`; nothing is typed from memory (C5).
- Figures are saved by a stage script and inserted as files, never as screenshots of a notebook.
- No claim of address-level or individual-level detail (C1).

## Demo script

Follow `build/api.md`'s demo path. Run it from a clean checkout during G5, with dependencies
installed ahead of time, so the live version has no surprises. If the app fails live, fall back to
the client screenshot already in the deck and continue — the deck and the report are the artifacts
that must be complete.

## Q&A preparation

The professor's questions will land on the four things the assignment asks us to state: the
assumptions (A1–A5), the constraints (C1–C5), the technologies, and why this model over the
others. Keep `build/modeling.md`'s comparison table to hand for the last one. Expect a question on
why preprocessing lives inside the `Pipeline`; answer with the leakage and pickle arguments in
`build/pipeline.md`.
