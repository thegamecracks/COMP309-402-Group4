import { afterEach, expect, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import type { Count, DecisionResult, ManifestModel, SampleRow } from '../src/api/model';
import ModelCard from '../src/components/ModelCard';

const candidate = (
  id: string,
  label: string,
  averagePrecision: number,
  low: number,
  high: number,
  threshold: number,
): ManifestModel => ({
  id,
  label,
  algorithm: 'logistic_regression',
  tier: 'smote',
  encoding: 'cyclic',
  threshold,
  metrics: {
    precision: 0.5,
    recall: 0.5,
    f1: 0.5,
    average_precision: averagePrecision,
    average_precision_ci: { low, high },
    roc_auc: 0.7,
  },
});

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

const decision = (model: string, verdict: string, probability: number): DecisionResult => ({
  decision: verdict,
  probability,
  threshold: 0.2,
  model,
});

const VRU_MODEL = candidate('vru-logistic_regression-smote', 'VRU', 0.5, 0.4, 0.6, 0.2);
const BICYCLE_MODEL = candidate('bicycle-decision_tree-weighted', 'BICYCLE', 0.056, 0.051, 0.061, 0.45);

interface CardProps {
  candidates?: ManifestModel[];
  decisions?: DecisionResult[] | null;
  row?: SampleRow | null;
  loadingModels?: boolean;
  fetching?: boolean;
  error?: string | null;
  updating?: boolean;
}

const Card = (props: CardProps) => (
  <ModelCard
    candidates={props.candidates ?? [VRU_MODEL, BICYCLE_MODEL]}
    decisions={props.decisions ?? null}
    row={props.row ?? null}
    loadingModels={props.loadingModels ?? false}
    fetching={props.fetching ?? false}
    error={props.error ?? null}
    updating={props.updating ?? false}
  />
);

afterEach(cleanup);

test('models are grouped by label with full names, AP, and cutoffs before prediction', () => {
  render(() => <Card />);

  expect(screen.getByText('VRU')).toBeInTheDocument();
  expect(screen.getByText('BICYCLE')).toBeInTheDocument();
  expect(screen.getByText('vru-logistic_regression-smote')).toBeInTheDocument();
  expect(screen.getByText('bicycle-decision_tree-weighted')).toBeInTheDocument();
  expect(screen.getByText('0.500')).toBeInTheDocument();
  expect(screen.getByText('0.056')).toBeInTheDocument();
  expect(screen.getByText('0.200')).toBeInTheDocument();
  expect(screen.getByText('0.450')).toBeInTheDocument();
  expect(screen.getAllByText('—')).toHaveLength(4);
});

test('a prediction adds probability and a normalized answer with the raw decision as a tooltip', () => {
  render(() => (
    <Card decisions={[decision(VRU_MODEL.id, 'not VRU', 0.21), decision(BICYCLE_MODEL.id, 'BICYCLE', 0.73)]} />
  ));

  expect(screen.getByText('0.210')).toBeInTheDocument();
  expect(screen.getByText('0.730')).toBeInTheDocument();
  expect(screen.getByText('no').closest('td')).toHaveAttribute('title', 'not VRU');
  expect(screen.getByText('yes').closest('td')).toHaveAttribute('title', 'BICYCLE');
});

test('an active test row marks and tints each candidate against its own label', () => {
  render(() => (
    <Card row={row()} decisions={[decision(VRU_MODEL.id, 'VRU', 0.61), decision(BICYCLE_MODEL.id, 'BICYCLE', 0.73)]} />
  ));

  expect(screen.getByText('Test row #340')).toBeInTheDocument();
  expect(screen.getByText('✔ matches')).toBeInTheDocument();
  expect(screen.getByText('✔')).toBeInTheDocument();
  expect(screen.getByText('✗')).toBeInTheDocument();
  expect(screen.getByText(VRU_MODEL.id).closest('tr')).toHaveClass('bg-green-50');
  expect(screen.getByText(VRU_MODEL.id).closest('tr')).toHaveClass('dark:bg-green-950/40');
  expect(screen.getByText(BICYCLE_MODEL.id).closest('tr')).toHaveClass('bg-red-50');
  expect(screen.getByText(BICYCLE_MODEL.id).closest('tr')).toHaveClass('dark:bg-red-950/40');
});

test('the test-row header reports a miss for the top-ranked candidate', () => {
  render(() => <Card row={row({ VRU: false })} decisions={[decision(VRU_MODEL.id, 'VRU', 0.61)]} />);

  expect(screen.getByText('✗ misses')).toBeInTheDocument();
  expect(screen.getByText(VRU_MODEL.id).closest('tr')).toHaveClass('bg-red-50');
});

test('no markers or tint appear once the inputs have moved off the row', () => {
  render(() => <Card decisions={[decision(VRU_MODEL.id, 'VRU', 0.61)]} row={null} />);

  expect(screen.queryByText('Test row #340')).toBeNull();
  expect(screen.queryByText('✔')).toBeNull();
  expect(screen.queryByText('✗')).toBeNull();
  expect(screen.getByText(VRU_MODEL.id).closest('tr')).not.toHaveClass('bg-green-50');
  expect(screen.getByText(VRU_MODEL.id).closest('tr')).not.toHaveClass('bg-red-50');
});

test('the spinner appears beside the Models heading while predicting or updating', () => {
  render(() => <Card fetching={true} />);
  expect(screen.getByText('Models')).toBeInTheDocument();
  expect(screen.getByText('Predicting…')).toBeInTheDocument();

  cleanup();
  render(() => <Card fetching={true} updating={true} decisions={[decision(VRU_MODEL.id, 'VRU', 0.61)]} />);
  expect(screen.getByText('Updating…')).toBeInTheDocument();
});

test('an in-flight update dims only the probability and answer cells', () => {
  render(() => <Card decisions={[decision(VRU_MODEL.id, 'VRU', 0.61)]} updating={true} />);

  expect(screen.getByText('0.610').closest('td')).toHaveClass('opacity-60');
  expect(screen.getByText('yes').closest('td')).toHaveClass('opacity-60');
  expect(screen.getByText(VRU_MODEL.id).closest('td')).not.toHaveClass('opacity-60');
  expect(screen.getByText('0.500').closest('td')).not.toHaveClass('opacity-60');
  expect(screen.getByText('0.200').closest('td')).not.toHaveClass('opacity-60');
});

test('loading models and request errors are reported in the card', () => {
  render(() => <Card loadingModels={true} />);

  expect(screen.getByText('Loading candidates…')).toBeInTheDocument();
  expect(screen.queryByRole('table')).toBeNull();

  cleanup();
  render(() => <Card candidates={[]} error="models: 503 Service Unavailable" />);

  expect(screen.getByText('models: 503 Service Unavailable')).toBeInTheDocument();
  expect(screen.queryByText('No candidates.')).toBeNull();
});
