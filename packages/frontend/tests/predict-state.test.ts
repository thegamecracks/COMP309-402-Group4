import { expect, test } from '@rstest/core';
import { asDone, asFailed, IDLE, isBusy, type PredictState } from '../src/lib/predict-state';

const DONE: PredictState = {
  kind: 'done',
  result: { prediction: 'vulnerable road user', probability: 0.712, model: 'best.pkl' },
};

test('asDone narrows done states and rejects the rest', () => {
  expect(asDone(DONE)?.result.probability).toBe(0.712);
  expect(asDone(IDLE)).toBeNull();
  expect(asDone({ kind: 'busy' })).toBeNull();
});

test('asFailed narrows failed states and rejects the rest', () => {
  expect(asFailed({ kind: 'failed', message: 'OCC_HOUR: required' })?.message).toBe('OCC_HOUR: required');
  expect(asFailed(DONE)).toBeNull();
});

test('isBusy is only true while a request is in flight', () => {
  expect(isBusy({ kind: 'busy' })).toBe(true);
  expect(isBusy(DONE)).toBe(false);
  expect(isBusy(IDLE)).toBe(false);
});
