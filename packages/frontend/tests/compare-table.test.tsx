import { afterEach, expect, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import type { Count, DecisionResult, ManifestModel, SampleRow } from '../src/api/model';
import CompareTable from '../src/components/CompareTable';

/**
 * The candidate matrix against one held-out row: each candidate is marked correct or
 * wrong against the label it predicts, and the marks disappear once the row is gone.
 */

const row = (overrides: Partial<SampleRow> = {}): SampleRow => ({
  index: 340 as Count,
  OCC_HOUR: 20,
  OCC_DOW: 'Tuesday',
  OCC_MONTH: 'May',
  LAT_WGS84: 43.6660597051634,
  LONG_WGS84: -79.3850327474512,
  VRU: true,
  BICYCLE: false,
  ...overrides,
});

const candidate = (id: string, label: string): ManifestModel => ({
  id,
  label,
  algorithm: 'logistic_regression',
  tier: 'smote',
  encoding: 'cyclic',
  threshold: 0.2,
  metrics: {
    precision: 0.5,
    recall: 0.5,
    f1: 0.5,
    average_precision: 0.5,
    average_precision_ci: { low: 0.4, high: 0.6 },
    roc_auc: 0.7,
  },
});

const VRU_MODEL = candidate('vru-logistic_regression-smote', 'VRU');
const CYCLIST_MODEL = candidate('bicycle-logistic_regression-smote', 'BICYCLE');

const decision = (model: string, verdict: string): DecisionResult => ({
  decision: verdict,
  probability: 0.61,
  threshold: 0.2,
  model,
});

afterEach(cleanup);

test('each candidate is marked against the label it predicts', () => {
  // The row is a VRU collision that is not a cyclist, so the VRU candidate's "VRU" is
  // right and the cyclist candidate's "not BICYCLE" is right for a different reason.
  render(() => (
    <CompareTable
      decisions={[decision(VRU_MODEL.id, 'VRU'), decision(CYCLIST_MODEL.id, 'not BICYCLE')]}
      candidates={[VRU_MODEL, CYCLIST_MODEL]}
      row={row()}
    />
  ));

  expect(screen.getAllByText('✔')).toHaveLength(2);
  expect(screen.queryAllByText('✗')).toHaveLength(0);
});

test('a candidate that misses the row is marked wrong', () => {
  render(() => <CompareTable decisions={[decision(VRU_MODEL.id, 'not VRU')]} candidates={[VRU_MODEL]} row={row()} />);

  expect(screen.getByText('✗')).toBeInTheDocument();
  expect(screen.queryByText('✔')).toBeNull();
});

test('no marks appear once the inputs have moved off the row', () => {
  render(() => <CompareTable decisions={[decision(VRU_MODEL.id, 'VRU')]} candidates={[VRU_MODEL]} row={null} />);

  expect(screen.queryByText('✔')).toBeNull();
  expect(screen.queryByText('✗')).toBeNull();
  expect(screen.queryByText('Row')).toBeNull();
});
