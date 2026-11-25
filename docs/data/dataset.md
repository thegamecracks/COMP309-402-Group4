# Dataset

Status: **not selected.** The choice and its label definition are recorded in
`../adr/0001-dataset-selection.md`; this file is where the chosen dataset's facts live.
Sections 1 and 2 hold for any TPS open dataset and apply now.

## 1. Acquisition

TPS pages sit behind Cloudflare, so automated fetching fails. A group member downloads by hand
and commits the result:

1. Open the dataset's page from the Crime Reporting or Open Data dashboards on
   <https://www.tps.ca/data-maps/data-analytics/>.
2. Use the page's **download** tab and take the spreadsheet/CSV, plus the **metadata file** — the
   metadata file is the authoritative source for column descriptions.
3. Commit both to `data/raw/` unchanged, alongside a `data/raw/SOURCE.md` recording the dataset
   name, page URL, download date, and the licence or attribution TPS asks for.
4. Never edit a file in `data/raw/`; cleaning writes to `data/processed/`.

The committed snapshot is deliberate: it makes the pipeline reproducible on every machine and
keeps the demo working offline.

## 2. Caveats that apply to every TPS occurrence dataset

- **Location is offset** to the nearest road-intersection node to protect privacy. Treat
  coordinates as neighbourhood-level; C1 in `../brief/scope.md` governs what may be claimed.
- **The data is preliminary and unverified** — supplied by reporting parties, not confirmed by
  investigation (A4).
- **No personal information** is released under MFIPPA, and we introduce none (C2).
- Records describe *reported* occurrences only (A1).

## 3. What to record when the dataset lands

Fill these in on selection; until then the doc is incomplete by design, and G1 in
`../schedule.md` is not met.

- **Schema table** — one row per column: name, dtype as read by pandas, observed range or value
  set, description from the metadata file, and a note on missingness or dirty values.
- **Label** — the source column(s), the exact rule that turns them into classes, and the
  treatment of blank or `UNKNOWN` buckets. State the class balance as counts and proportions.
- **Identifier columns** — occurrence IDs and their uniqueness; duplicate check on the natural key.
- **Date fields** — which one marks the occurrence and which marks the report, their ranges, and
  the dtype trap (dates frequently arrive as strings).
- **Categorical buckets** — cardinality per column, and any bucket that is really "unknown".
- **Numeric outliers** — value fields such as cost, and whether they are errors, caps, or genuine.
- **Leakage candidates** — columns that only exist after the outcome is known; these go to A3's
  exclusion list rather than into the feature set.
