import { afterEach, expect, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import { createSignal, flush } from 'solid-js';
import type { Count, SampleRow } from '../src/api/model';
import RowDrawer from '../src/components/RowDrawer';

const row = (index: number): SampleRow => ({
  index: index as Count,
  OCC_HOUR: 8,
  OCC_DOW: 'Monday',
  OCC_MONTH: 'January',
  LAT_WGS84: 43.65,
  LONG_WGS84: -79.38,
  VRU: true,
  BICYCLE: false,
});

const ROWS = [row(3), row(7)];

interface HarnessProps {
  startOpen: boolean;
  error?: string | null;
  loading?: boolean;
}

/** The drawer with its open state held here, so a click can be read back from the DOM. */
const Harness = (props: HarnessProps) => {
  const [open, setOpen] = createSignal(props.startOpen);
  return (
    <RowDrawer
      open={open()}
      onToggle={setOpen}
      rows={ROWS}
      loading={props.loading ?? false}
      error={props.error ?? null}
      caption="250 of 69983 held-out rows"
      selected={null}
      onPick={() => {}}
    />
  );
};

afterEach(cleanup);

test('a closed drawer shows the toggle and no rows', () => {
  render(() => <Harness startOpen={false} />);

  expect(screen.getByRole('button', { name: /Test rows/ })).toHaveAttribute('aria-expanded', 'false');
  expect(screen.queryByRole('listbox')).toBeNull();
});

test('the toggle opens the drawer and reports it', () => {
  render(() => <Harness startOpen={false} />);

  screen.getByRole('button', { name: /Test rows/ }).click();
  flush();

  expect(screen.getByRole('button', { name: /Test rows/ })).toHaveAttribute('aria-expanded', 'true');
  expect(screen.getAllByRole('option')).toHaveLength(2);
});

test('Escape closes the drawer', () => {
  render(() => <Harness startOpen={true} />);

  document.getElementById('test-rows')?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  flush();

  expect(screen.queryByRole('listbox')).toBeNull();
  expect(screen.getByRole('button', { name: /Test rows/ })).toHaveAttribute('aria-expanded', 'false');
});

test('a failed request is reported instead of a list', () => {
  render(() => <Harness startOpen={true} error="rows: 503 Service Unavailable" />);

  expect(screen.getByText('rows: 503 Service Unavailable')).toBeInTheDocument();
  expect(screen.queryByRole('listbox')).toBeNull();
});

test('the caption says what the rows are', () => {
  render(() => <Harness startOpen={true} />);

  expect(screen.getByText('250 of 69983 held-out rows')).toBeInTheDocument();
});

test('a pending request says it is loading', () => {
  render(() => <Harness startOpen={true} loading={true} />);

  expect(screen.getByText('Loading rows…')).toBeInTheDocument();
  expect(screen.queryByRole('listbox')).toBeNull();
});
