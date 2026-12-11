import { expect, test } from '@rstest/core';
import { parseAllDecisions } from '../src/lib/api';

test('reads the documented decisions envelope', () => {
  expect(
    parseAllDecisions({
      decisions: [
        { decision: 'VRU', probability: 0.72, threshold: 0.55, model: 'vru-lr-smote' },
        { decision: 'not VRU', probability: 0.31, threshold: 0.08, model: 'vru-dt-none' },
      ],
    }),
  ).toEqual([
    { model: 'vru-lr-smote', decision: 'VRU', probability: 0.72, threshold: 0.55, value: null },
    { model: 'vru-dt-none', decision: 'not VRU', probability: 0.31, threshold: 0.08, value: null },
  ]);
  expect(parseAllDecisions({ decisions: [] })).toEqual([]);
});

test('reads the scaffold map as one value per candidate', () => {
  expect(parseAllDecisions({ model_1: { value: 0.4 }, model_2: { value: 0.6 } })).toEqual([
    { model: 'model_1', decision: null, probability: null, threshold: null, value: 0.4 },
    { model: 'model_2', decision: null, probability: null, threshold: null, value: 0.6 },
  ]);
});

test('skips malformed rows and rejects bodies with no rows', () => {
  expect(parseAllDecisions({ decisions: [{ decision: 'VRU' }, { model: 'a', probability: 0.2 }] })).toEqual([
    { model: 'a', decision: null, probability: 0.2, threshold: null, value: null },
  ]);
  expect(parseAllDecisions(null)).toBeNull();
  expect(parseAllDecisions({ decisions: 'nope' })).toBeNull();
  expect(parseAllDecisions({ model_1: {} })).toBeNull();
});
