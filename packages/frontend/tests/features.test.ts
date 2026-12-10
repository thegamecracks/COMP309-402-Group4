import { expect, test } from '@rstest/core';
import { normalizeNodes, parseErrorBody, parseModels } from '../src/lib/api';
import { buildRequest, DAYS, HOURS_PER_DAY, inBounds, MONTHS, parseFrom, TRAINING_BOUNDS } from '../src/lib/features';

test('parseFrom returns the matching name or falls back to the first', () => {
  expect(parseFrom(DAYS, 'Wednesday')).toBe('Wednesday');
  expect(parseFrom(DAYS, 'notaday')).toBe('Monday');
  expect(parseFrom(MONTHS, 'notamonth')).toBe('January');
});

test('buildRequest maps to the bundle feature names', () => {
  expect(buildRequest(17, 'Wednesday', 'September', { lat: 43.6532, lng: -79.3832 })).toEqual({
    OCC_HOUR: 17,
    OCC_DOW: 'Wednesday',
    OCC_MONTH: 'September',
    LAT_WGS84: 43.6532,
    LONG_WGS84: -79.3832,
  });
});

test('day and month names match the trained categories', () => {
  expect(DAYS).toHaveLength(7);
  expect(MONTHS).toHaveLength(12);
  expect(HOURS_PER_DAY).toBe(24);
});

test('training bounds bracket Toronto and classify points correctly', () => {
  expect(TRAINING_BOUNDS.south).toBeLessThan(TRAINING_BOUNDS.north);
  expect(TRAINING_BOUNDS.west).toBeLessThan(TRAINING_BOUNDS.east);
  expect(inBounds({ lat: 43.6532, lng: -79.3832 })).toBe(true);
  expect(inBounds({ lat: 43.7, lng: -79.4 })).toBe(true);
  expect(inBounds({ lat: 43.9, lng: -79.4 })).toBe(false);
  expect(inBounds({ lat: 0, lng: 0 })).toBe(false);
});

test('parseErrorBody flattens the validation envelope', () => {
  expect(parseErrorBody({ errors: { OCC_HOUR: 'required', OCC_DOW: 'must be a day name' } })).toEqual({
    OCC_HOUR: 'required',
    OCC_DOW: 'must be a day name',
  });
  expect(parseErrorBody({ message: 'boom' })).toEqual({});
  expect(parseErrorBody(null)).toEqual({});
});

test('parseModels reads the pending registry and rejects the scaffold null', () => {
  const candidate = {
    id: 'lr-smote-balanced',
    label: 'VRU',
    algorithm: 'logistic_regression',
    balance: 'smote',
    class_weight: 'balanced',
    metrics: { precision: 0.7, recall: 0.6, f1: 0.65, average_precision: 0.68, roc_auc: 0.8 },
  };
  expect(parseModels({ default: candidate.id, models: [candidate] })).toEqual({
    default: candidate.id,
    models: [candidate],
  });
  expect(parseModels(null)).toBeNull();
  expect(parseModels({ models: [] })).toBeNull();
  expect(parseModels({ default: 'best', models: ['nope', { id: 1 }] })).toEqual({ default: 'best', models: [] });
});

test('normalizeNodes reads {lat, lng} nodes, bare or wrapped', () => {
  expect(
    normalizeNodes([
      { lat: 43.65, lng: -79.38 },
      { lat: 43.7, lng: -79.4 },
    ]),
  ).toEqual([
    { lat: 43.65, lng: -79.38 },
    { lat: 43.7, lng: -79.4 },
  ]);
  expect(normalizeNodes({ nodes: [{ lat: 43.65, lng: -79.38 }] })).toEqual([{ lat: 43.65, lng: -79.38 }]);
  expect(normalizeNodes(['nope', { lat: 'x', lng: -79.38 }, [43.7, -79.4]])).toEqual([]);
});
