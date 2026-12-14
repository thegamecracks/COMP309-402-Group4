import { expect, test } from '@rstest/core';
import type { DecisionResult } from '../src/api/model';
import { rowFor } from '../src/lib/decision';

const VRU: DecisionResult = { decision: 'VRU', probability: 0.72, threshold: 0.4, model: 'vru-decision_tree-weighted' };
const BICYCLE: DecisionResult = {
  decision: 'not BICYCLE',
  probability: 0.31,
  threshold: 0.5,
  model: 'bicycle-logistic_regression-smote',
};

test('rowFor picks the selected candidate out of the batch', () => {
  expect(rowFor([VRU, BICYCLE], 'bicycle-logistic_regression-smote')).toBe(BICYCLE);
  expect(rowFor([VRU, BICYCLE], 'vru-decision_tree-weighted')).toBe(VRU);
});

test('rowFor returns null for an id the batch does not carry', () => {
  expect(rowFor([VRU, BICYCLE], 'vru-logistic_regression-none-cyclic')).toBeNull();
  expect(rowFor([VRU, BICYCLE], null)).toBeNull();
  expect(rowFor([], 'vru-decision_tree-weighted')).toBeNull();
});
