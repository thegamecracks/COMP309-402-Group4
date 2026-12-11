# Name the cyclist label `BICYCLE`

**Status: accepted 2026-12-10. Supersedes ADR 0001's name for the secondary label only. Its rule,
its exclusions, and the primary label stand.**

The derived cyclist label was `BICYCLE_LABEL` because `add_labels` read the raw participant flag
`BICYCLE` from the same frame it wrote the label into, and stage 2 dropped the raw flag afterwards.
The suffix named that ordering accident rather than the column: `dataset.md` §3.2 already called it
"secondary label `BICYCLE`", `DROPPED_COLUMNS` described `BICYCLE` as "the label itself, replaced by
the derived label", and every candidate id carried `bicycle_label-` for it.

## Decision

- `SECONDARY_LABEL` is `"BICYCLE"`. `add_labels` consumes the participant flags and drops them in
  the same step, so no frame ever holds a raw `BICYCLE` beside a derived one, and `kept_frame`'s
  contract becomes "the participant flags are consumed by the label derivation and do not survive".
- `DROPPED_COLUMNS` keeps its `BICYCLE` and `PEDESTRIAN` entries, because the source columns still
  leave and their reason is unchanged. Stage 2 counts them before the derivation runs, so the
  cleaned file's `dropped_columns` record is what it was.
- Candidate ids lose the suffix: `bicycle-decision_tree-smote`.

## Considered options

- **Keep the suffix and rename only the wire label.** Two names for one column, and the frame's name
  is the one every stage, test, and document reads.
- **Rename the raw flag to `BICYCLE_FLAG`.** Renames a Toronto Police Service column in
  `dataset.md`'s schema table, which transcribes the source rather than naming it for us.

## Consequences

- **Stage 2 fails loudly if the order regresses.** `clean.py`'s guard raises `cleaned frame lost
  named columns` rather than writing a frame whose label was dropped as a raw flag, and the drop
  list is filtered against the label names so a name in both lists is read as the label.
- **`POSITIVE_NAMES` collapses** to identity for the secondary label. It stays because it is the
  one place that says which class a decision names, and `api.md` reports that string.
- **`models/*.json` change** with the label string; `data/processed/` and `figures/` regenerate and
  are not committed. A caller holding a saved `bicycle_label-…` id breaks, so `api.md`'s examples
  move with it.
