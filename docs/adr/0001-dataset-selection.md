# Dataset selection

**Status: proposed** — decided at the group meeting, then this ADR is accepted and its chosen
dataset's label rule is written into `../data/dataset.md`.

The assignment's PDF names bicycle thefts as the dataset, while the professor allows any dataset
from the Crime Reporting Dashboards on <https://www.tps.ca/data-maps/data-analytics/>. Those
dashboards are visualization only and carry no CSV; the files behind them are published on the TPS
Open Data site, <https://data.tps.ca/pages/open-data>. We take the professor's latitude but keep
the deliverable shape the PDF implies: a categorical label that a police analyst and a member of
the public can each act on. Candidates are judged on the criteria below, and the group is most
likely to pick something other than bicycle thefts.

## Criteria

1. **A real categorical label.** Two or more populated classes, neither near-constant, derivable
   from documented columns without inventing the outcome.
2. **Enough rows** to split, train, and score honestly once missing rows are dropped.
3. **Feature variety** beyond date and location, so feature selection has something to select.
4. **Manageable missingness** — the label column itself is populated, and features can be
   imputed without fabricating the answer.
5. **Defensible in Q&A.** The label and the advice drawn from it must survive "what would this
   actually tell someone?".
6. **Both audiences.** The outcome must concentrate geographically (police) and depend on
   circumstances a person controls (public).

## Considered options

Crime Reporting Dashboards: Community Safety Indicators, Shootings, Homicide, Fatal Collisions,
Bicycle Thefts, Hate Crimes. Open Data Dashboards: Assault, Auto Theft, Break & Enter, Robbery,
Theft Over, Theft From Motor Vehicle, Bicycle Thefts. Whichever candidate wins, its CSV and
metadata come from the matching dataset page on <https://data.tps.ca/pages/open-data>.

| Candidate | Note |
| --- | --- |
| Bicycle Thefts | The PDF's default, and its label ("returned or not") is the clearest binary in the list. Known weaknesses: recoveries are a small minority, and bike descriptors (make, model, colour) are sparsely filled. |
| Auto Theft, Break & Enter, Robbery, Theft Over, Theft From Motor Vehicle, Assault | Open Data dashboards, so occurrence-level records with recovery or clearance style outcomes; each needs its label rule checked against the metadata file before it can be accepted. |
| Shootings, Homicide, Fatal Collisions | Small row counts per year, which strains an honest split, and the outcomes are the least actionable for a member of the public. |
| Hate Crimes, Community Safety Indicators | Hate Crimes has a usable categorical outcome but a small, sensitive population; Community Safety Indicators is an aggregate dashboard rather than occurrence records, which breaks criteria 1 and 3. |

Nothing in the table is verified against a downloaded file yet: criteria 1–4 are settled from the
metadata file, not from the dashboard's description.

## Consequences

Accepting this ADR fixes the dataset for the rest of the week (C3 leaves no room to restart), so it
must name the dataset **and** the exact label rule, including how blank or `UNKNOWN` buckets are
treated. The submission filename in `../brief/assignment.md` assumes bicycle thefts and becomes an
open question for the professor if another dataset wins.
