import type { ComparisonRequest, SampleRow } from '../api/model';

/** Which rows the table lists: every row, only VRU positives, or only its negatives. */
export type RowFilter = 'all' | 'positive' | 'negative';

/** The filter chips, so the table and its tests read the same list. */
export const ROW_FILTERS: readonly { value: RowFilter; label: string }[] = [
  { value: 'all', label: 'All' },
  { value: 'positive', label: 'VRU +' },
  { value: 'negative', label: 'VRU −' },
];

/**
 * The rows a filter keeps, in the order the artifact served them.
 *
 * VRU is 4.6% positive on the split, so the sample is drawn half positive and half
 * negative; the filter is how a reader reaches a collision worth showing without
 * scrolling past the negatives that outnumber it.
 */
export const filterRows = (rows: readonly SampleRow[], filter: RowFilter): SampleRow[] =>
  filter === 'all' ? [...rows] : rows.filter((row) => (filter === 'positive' ? row.VRU : !row.VRU));

/**
 * Whether the row carries a candidate's label, or null when the label is not one the
 * artifact reports.
 *
 * The artifact carries both true labels as booleans, so a candidate is compared against
 * the one it predicts rather than against a decision string.
 */
export const rowLabel = (row: SampleRow, label: string | null): boolean | null => {
  if (label === 'VRU') return row.VRU;
  if (label === 'BICYCLE') return row.BICYCLE;
  return null;
};

/**
 * Whether a candidate's decision matches the row's true label, or null when it cannot be
 * told: no decision yet, or a label the artifact does not report.
 *
 * A decision is the positive class name when the probability clears the candidate's
 * cutoff and its negation otherwise (``docs/build/api.md``), and the positive class name
 * is the label's own name for both labels, so naming the label is naming the positive
 * decision.
 */
export const matchesLabel = (row: SampleRow, label: string | null, decision: string | null): boolean | null => {
  const truth = rowLabel(row, label);
  if (truth === null || label === null || decision === null) return null;
  return (decision === label) === truth;
};

/** Whether two rows carry the same five feature values, exactly. */
export const rowMatches = (row: SampleRow, request: ComparisonRequest): boolean =>
  row.OCC_HOUR === request.OCC_HOUR &&
  row.OCC_DOW === request.OCC_DOW &&
  row.OCC_MONTH === request.OCC_MONTH &&
  row.LAT_WGS84 === request.LAT_WGS84 &&
  row.LONG_WGS84 === request.LONG_WGS84;
