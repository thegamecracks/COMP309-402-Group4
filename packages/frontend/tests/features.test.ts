import { expect, test } from '@rstest/core';
import { normalizeNodes, parseErrorBody } from '../src/lib/api';
import { buildRequest, DAYS, MONTHS } from '../src/lib/features';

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
  expect(DAYS).toContain('Wednesday');
  expect(MONTHS).toContain('September');
});

test('parseErrorBody flattens the validation envelope', () => {
  expect(parseErrorBody({ errors: { OCC_HOUR: 'required', OCC_DOW: 'must be a day name' } })).toEqual({
    OCC_HOUR: 'required',
    OCC_DOW: 'must be a day name',
  });
  expect(parseErrorBody({ message: 'boom' })).toEqual({});
  expect(parseErrorBody(null)).toEqual({});
});

test('normalizeNodes accepts object and tuple shapes', () => {
  expect(normalizeNodes([{ lat: 43.65, lng: -79.38 }, [43.7, -79.4]])).toEqual([
    { lat: 43.65, lng: -79.38 },
    { lat: 43.7, lng: -79.4 },
  ]);
  expect(normalizeNodes({ nodes: [{ latitude: 43.65, longitude: -79.38 }] })).toEqual([{ lat: 43.65, lng: -79.38 }]);
  expect(normalizeNodes(['nope', { lat: 'x', lng: -79.38 }])).toEqual([]);
});
