# Raw snapshot provenance

Everything in this directory is a read-only snapshot. Cleaning writes to `../processed/`;
nothing here is edited after download (see `../../docs/data/dataset.md` §1).

## Chosen dataset

- **Name:** Traffic Collisions Open Data (ASR-T-TBL-001)
- **Dataset page:** <https://data.tps.ca/datasets/bc4c72a793014a55a674984ef175a6f3/about>
- **Retrieved:** 2026-11-25
- **Licence:** Open Government Licence – Ontario, version 1.1 — full text in `LICENSE.md`.
  Required attribution: "Contains information licensed under the Open Government Licence –
  Ontario."
- **Selected by:** `../../docs/adr/0001-dataset-selection.md` (accepted 2026-11-25).

### Files

| File                                                      | Bytes      | SHA-256                                                            |
| --------------------------------------------------------- | ---------- | ------------------------------------------------------------------ |
| `Traffic_Collisions_Open_Data_8128730402587031536.csv.gz` | 35,917,885 | `2955f4a90c3abf103e5cf4820bf58d4364d4884550b326d004d8454514117737` |
| `PSDP_Open_Data_Documentation_2026-11-10.pdf`             | 722,537    | `406d313f6a714bca8a9821811918b5d2da7d164528afa723846349a8151a6844` |
| `LICENSE.md`                                              | 5,276      | —                                                                  |

The CSV was downloaded plain, hashed
(`fac7a69cb86a4e998affcd232b32930800d9a30b23ab781adc52d24ae63a81d5`, 158,993,652 bytes,
841,092 rows × 23 columns), then compressed with `gzip -9 -n` and the plain file removed. The
content is byte-identical after `gzip -d`; only the container changed. This was necessary because
the plain CSV is 151.6 MiB and GitHub rejects files over 100 MiB, so "committed unchanged"
could not be honoured in plain form. `-n` omits the gzip timestamp, so re-running the compression
on the same download reproduces the same bytes. Every loader in this repo globs
`*.csv*`, so it reads the compressed file directly.

The PDF is the file behind the dataset page's **Download Documentation** link, saved under the
date printed on its cover ("Updated: November 10, 2026"). Its Traffic Collisions section
(pp. 17–19) is the authority for the column descriptions in `../../docs/data/dataset.md` §3.

## Record of a rejected candidate

`Auto_Theft_Open_Data_4481082360476864088.csv.gz` (4,763,978 bytes, SHA-256
`5b67c95169fdfb72bb541033c6ac087bb09570d241689cf40d27b6742b894bcc`) is kept only so
`../../scripts/verify_adr_0001.py` can reproduce the rejection in ADR 0001. It is not an input
to the pipeline. It was compressed the same way (`gzip -9 -n`); the plain file hashed
`4aea9de9193a15ca111ed686d8cade50d53829416a37d7b3014db26b3093c41e`.

## Not in this directory

- The Open Data site also offers KML, Shapefile and GeoJSON for the chosen dataset. We take the
  CSV only; the geographic formats add nothing the features need.
- No data dictionary in machine-readable form was published, so the PDF is the metadata file.
