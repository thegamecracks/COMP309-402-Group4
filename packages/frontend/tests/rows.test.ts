import { expect, test } from '@rstest/core';
import type { Count, SampleRow } from '../src/api/model';
import { filterRows, matchesLabel, rowLabel, rowMatches } from '../src/lib/rows';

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

test('rowMatches compares the five feature values exactly', () => {
  const picked = { ...ROWS[0], LAT_WGS84: 43.7028788545426, LONG_WGS84: -79.5037893471226 };
  const request = {
    OCC_HOUR: 8,
    OCC_DOW: 'Monday' as const,
    OCC_MONTH: 'January' as const,
    LAT_WGS84: 43.7028788545426,
    LONG_WGS84: -79.5037893471226,
  };

  expect(rowMatches(picked, request)).toBe(true);
  expect(rowMatches(picked, { ...request, OCC_HOUR: 9 })).toBe(false);
  expect(rowMatches(picked, { ...request, LAT_WGS84: 43.7028788545427 })).toBe(false);
});

test('rowLabel reads the label the candidate predicts, not the other one', () => {
  const cyclist = row(3, false);
  const both = { ...cyclist, BICYCLE: true };

  expect(rowLabel(both, 'VRU')).toBe(false);
  expect(rowLabel(both, 'BICYCLE')).toBe(true);
  expect(rowLabel(both, 'PEDESTRIAN')).toBeNull();
  expect(rowLabel(both, null)).toBeNull();
});

test('matchesLabel compares a decision with the label the row carries', () => {
  const positive = row(3, true);

  expect(matchesLabel(positive, 'VRU', 'VRU')).toBe(true);
  expect(matchesLabel(positive, 'VRU', 'not VRU')).toBe(false);
  expect(matchesLabel(positive, 'BICYCLE', 'BICYCLE')).toBe(false);
  expect(matchesLabel(positive, 'BICYCLE', 'not BICYCLE')).toBe(true);
});

test('matchesLabel reports nothing while a decision is missing', () => {
  expect(matchesLabel(row(3, true), 'VRU', null)).toBeNull();
});
