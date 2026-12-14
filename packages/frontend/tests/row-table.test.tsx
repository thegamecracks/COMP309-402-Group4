import { afterEach, expect, rs, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import { flush } from 'solid-js';
import type { Count, SampleRow } from '../src/api/model';
import RowTable from '../src/components/RowTable';

/** A held-out row; only the fields a test reads are given values that differ. */
const row = (index: number, VRU: boolean, BICYCLE = false): SampleRow => ({
  index: index as Count,
  OCC_HOUR: 8,
  OCC_DOW: 'Monday',
  OCC_MONTH: 'January',
  LAT_WGS84: 43.65,
  LONG_WGS84: -79.38,
  VRU,
  BICYCLE,
});

const ROWS = [row(3, true), row(7, false), row(9, true, true)];

afterEach(cleanup);

test('clicking a row hands that row to the pick handler', () => {
  const onPick = rs.fn();
  render(() => <RowTable rows={ROWS} selected={null} onPick={onPick} />);

  screen.getByText('#7').click();

  expect(onPick).toHaveBeenCalledTimes(1);
  expect(onPick).toHaveBeenCalledWith(ROWS[1]);
});

test('the picked row is the only one marked selected', () => {
  render(() => <RowTable rows={ROWS} selected={7} onPick={() => {}} />);

  const selected = screen.getAllByRole('option').filter((option) => option.getAttribute('aria-selected') === 'true');

  expect(selected).toHaveLength(1);
  expect(selected[0]).toHaveTextContent('#7');
});

test('a filter chip narrows the list to one outcome', () => {
  render(() => <RowTable rows={ROWS} selected={null} onPick={() => {}} />);
  expect(screen.getAllByRole('option')).toHaveLength(3);

  screen.getByRole('button', { name: 'Show only VRU + rows' }).click();
  flush();

  expect(screen.getAllByRole('option')).toHaveLength(2);
  expect(screen.queryByText('#7')).toBeNull();
  expect(screen.getByRole('button', { name: 'Show only VRU + rows' })).toHaveAttribute('aria-pressed', 'true');
});

test('the arrow keys move the pick through the rows the filter shows', () => {
  const onPick = rs.fn();
  render(() => <RowTable rows={ROWS} selected={7} onPick={onPick} />);

  screen.getByRole('listbox').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));

  expect(onPick).toHaveBeenCalledWith(ROWS[2]);
});

test('the arrow keys stop at the end of the list', () => {
  const onPick = rs.fn();
  render(() => <RowTable rows={ROWS} selected={9} onPick={onPick} />);

  screen.getByRole('listbox').dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));

  expect(onPick).not.toHaveBeenCalled();
});

test('an empty filter says so instead of listing nothing', () => {
  render(() => <RowTable rows={[row(3, true)]} selected={null} onPick={() => {}} />);

  screen.getByRole('button', { name: 'Show only VRU − rows' }).click();
  flush();

  expect(screen.queryAllByRole('option')).toHaveLength(0);
  expect(screen.getByText('No rows match this filter.')).toBeInTheDocument();
});
