import { afterEach, expect, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import type { Count, SampleRow } from '../src/api/model';
import ExpectedAnswer from '../src/components/ExpectedAnswer';

const row = (overrides: Partial<SampleRow> = {}): SampleRow => ({
  index: 340 as Count,
  OCC_HOUR: 20,
  OCC_DOW: 'Tuesday',
  OCC_MONTH: 'May',
  LAT_WGS84: 43.6660597051634,
  LONG_WGS84: -79.3850327474512,
  VRU: true,
  BICYCLE: true,
  ...overrides,
});

afterEach(cleanup);

test('a correct decision is marked as a match', () => {
  render(() => <ExpectedAnswer row={row()} label="VRU" decision="VRU" />);

  expect(screen.getByText('Held-out row #340')).toBeInTheDocument();
  expect(screen.getByText('✔ matches')).toBeInTheDocument();
  expect(screen.getByText('yes')).toBeInTheDocument();
});

test('a wrong decision is marked as a miss', () => {
  render(() => <ExpectedAnswer row={row({ VRU: false })} label="VRU" decision="VRU" />);

  expect(screen.getByText('✗ misses')).toBeInTheDocument();
  expect(screen.getByText('no')).toBeInTheDocument();
});

test('the cyclist label is read from its own column, not the VRU one', () => {
  // A row can be a cyclist collision that the primary label also flags; answering for
  // BICYCLE has to read BICYCLE.
  render(() => <ExpectedAnswer row={row({ VRU: true, BICYCLE: false })} label="BICYCLE" decision="BICYCLE" />);

  expect(screen.getByText('✗ misses')).toBeInTheDocument();
});

test('the expected line names the label the candidate predicts', () => {
  render(() => <ExpectedAnswer row={row({ VRU: true, BICYCLE: false })} label="BICYCLE" decision="not BICYCLE" />);

  expect(screen.getByText('Expected BICYCLE')).toBeInTheDocument();
  expect(screen.getByText('✔ matches')).toBeInTheDocument();
});

test('no badge appears before a decision arrives', () => {
  render(() => <ExpectedAnswer row={row()} label="VRU" decision={null} />);

  expect(screen.queryByText('✔ matches')).toBeNull();
  expect(screen.queryByText('✗ misses')).toBeNull();
  expect(screen.getByText('—')).toBeInTheDocument();
});
