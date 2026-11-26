# Presentation and deck

One PowerPoint deck serves both the Report (10%) and the Presentation (10%) rubric items, which
is provisional pending open question 2 in `brief/assignment.md`. The deck carries the six required
report sections under their exact headings, then the live demo.

## Slide order

| Slides | Section (required heading) | Evidence it must show |
| --- | --- | --- |
| 1–3 | Executive summary | Problem, solution in one line, the headline finding with its number |
| 4–5 | Overview of the solution | Architecture: `data/` → predictor stages → pickle → Flask → Solid client, and the technologies (uv workspaces, scikit-learn, Flask, Bun/Solid) |
| 6–10 | Data exploration and findings | Field table, missingness chart, correlation heatmap, two or three distribution plots; tools named |
| 11–12 | Feature selection | The spatial encodings tried and their scores, ending on the one we kept (ADR 0003) |
| 13–14 | Data modelling | Cleaning decisions with the count each one changed, encoding and imbalance strategy, assumptions and constraints cited as A#/C# |
| 15–17 | Model building | Train/test protocol, algorithms tested, confusion matrices, ROC curves, comparison table, recommended model |
| 18–19 | Demo | What the audience is about to watch, then results of the live run |
| 20 | Close | Limitations (including that a click between intersections is an interpolation), next steps, references |

Executive summary and solution overview are written last (G5 in `schedule.md`), once the numbers
exist.

## Rules for the deck

- Every number traces to a file under `models/` or `figures/`; nothing is typed from memory (C5).
- Figures are saved by a stage script and inserted as files, never as screenshots of a notebook.
- Assumptions and constraints are cited as tokens (A1–A5, C1–C5 in `brief/scope.md`) so the
  grader can map each slide back to the statement it rests on.
- No slide claims address-level or individual-level detail (C1).

## Demo script

Follow `build/api.md`'s demo path. Run it from a clean checkout during G5, with dependencies
installed ahead of time, so the live version has no surprises. If the app fails live, fall back to the client screenshot
already in the deck and continue — the deck is the artifact that must be complete.

## Q&A preparation

The professor's questions will land on the four things the assignment asks us to state: the
assumptions (A1–A5), the constraints (C1–C5), the technologies, and why this model over the
others. Keep `build/modeling.md`'s comparison table to hand for the last one.
