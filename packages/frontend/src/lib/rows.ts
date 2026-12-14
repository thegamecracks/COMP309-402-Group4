import type { SampleRow } from '../api/model';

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
