import { expect, test } from '@rstest/core';
import type { Count, SampleRow } from '../src/api/model';
import { filterRows } from '../src/lib/rows';

/** A row whose only interesting field is the one each test is about. */
const row = (index: number, VRU: boolean): SampleRow => ({
  index: index as Count,
  OCC_HOUR: 8,
  OCC_DOW: 'Monday',
  OCC_MONTH: 'January',
  LAT_WGS84: 43.65,
  LONG_WGS84: -79.38,
  VRU,
  BICYCLE: false,
});

const ROWS = [row(3, true), row(7, false), row(9, true), row(12, false)];

test('the unfiltered list keeps the artifact order', () => {
  expect(filterRows(ROWS, 'all').map((r) => r.index)).toEqual([3, 7, 9, 12]);
});

test('the VRU filters keep one outcome each', () => {
  expect(filterRows(ROWS, 'positive').map((r) => r.index)).toEqual([3, 9]);
  expect(filterRows(ROWS, 'negative').map((r) => r.index)).toEqual([7, 12]);
});

test('filtering returns rows rather than copies of them', () => {
  // The table hands a row straight to the pick handler, so identity is what keeps the
  // picked row and the listed row the same object.
  expect(filterRows(ROWS, 'positive')[0]).toBe(ROWS[0]);
});
