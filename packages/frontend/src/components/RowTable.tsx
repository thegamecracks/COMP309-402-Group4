import { createEffect, createMemo, createSignal, For, Show } from 'solid-js';
import type { SampleRow } from '../api/model';
import { filterRows, ROW_FILTERS, type RowFilter } from '../lib/rows';

interface RowTableProps {
  /** The rows the artifact holds, in its order. */
  rows: readonly SampleRow[];
  /** The index of the row the inputs currently hold, so the list shows where they came from. */
  selected: number | null;
  onPick: (row: SampleRow) => void;
}

/** One true label, filled when the row carries it. */
const LabelPill = (props: { name: string; on: boolean }) => (
  <span
    class={[
      'rounded px-1 text-[10px] font-medium',
      props.on ? 'bg-blue-600 text-white' : 'bg-neutral-200 text-neutral-500 dark:bg-neutral-800 dark:text-neutral-400',
    ]}
  >
    {props.name}
  </span>
);

/**
 * The held-out rows, as a list a reader picks from.
 *
 * A listbox rather than a table of buttons: the rows are one choice out of many, and
 * arrow keys then move the choice the way a select does. Picking a row fills the form,
 * which the client already predicts for on every change, so no row has its own request.
 */
const RowTable = (props: RowTableProps) => {
  const [filter, setFilter] = createSignal<RowFilter>('all');
  const visible = createMemo(() => filterRows(props.rows, filter()));
  let list: HTMLDivElement | undefined;

  // The row a pick filled may be out of view after a filter change or a keyboard step.
  createEffect(
    () => props.selected,
    (index) => {
      if (index === null) return;
      list?.querySelector<HTMLElement>(`[data-row="${index}"]`)?.scrollIntoView({ block: 'nearest' });
    },
  );

  /** Move the pick by one row of the filtered list, stopping at its ends. */
  const step = (delta: number) => {
    const rows = visible();
    if (rows.length === 0) return;
    const at = rows.findIndex((row) => row.index === props.selected);
    const next = at === -1 ? (delta > 0 ? 0 : rows.length - 1) : Math.min(Math.max(at + delta, 0), rows.length - 1);
    // At an end there is no new row, and re-picking the same one would only re-send it.
    if (next === at) return;
    props.onPick(rows[next]);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    event.preventDefault();
    step(event.key === 'ArrowDown' ? 1 : -1);
  };

  return (
    <div class="flex min-h-0 flex-1 flex-col gap-2">
      <div class="flex gap-1">
        <For each={ROW_FILTERS}>
          {(chip) => (
            <button
              type="button"
              aria-pressed={filter() === chip.value ? 'true' : 'false'}
              aria-label={chip.label === 'All' ? 'Show every row' : `Show only ${chip.label} rows`}
              onClick={() => {
                setFilter(chip.value);
              }}
              class={[
                'rounded px-1.5 py-0.5 text-[11px] font-medium',
                filter() === chip.value
                  ? 'bg-neutral-800 text-white dark:bg-neutral-200 dark:text-neutral-900'
                  : 'bg-neutral-200 text-neutral-600 dark:bg-neutral-800 dark:text-neutral-300',
              ]}
            >
              {chip.label}
            </button>
          )}
        </For>
        <span class="ml-auto self-center text-[11px] tabular-nums text-neutral-500 dark:text-neutral-400">
          {visible().length}
        </span>
      </div>
      <div
        ref={(node) => (list = node)}
        role="listbox"
        aria-label="Held-out test rows"
        tabindex={0}
        onKeyDown={onKeyDown}
        class="min-h-0 flex-1 overflow-y-auto rounded border border-neutral-200 dark:border-neutral-800"
      >
        <Show
          when={visible().length > 0}
          fallback={<p class="p-2 text-xs text-neutral-500 dark:text-neutral-400">No rows match this filter.</p>}
        >
          <For each={visible()}>
            {(row) => (
              <div
                role="option"
                aria-selected={row.index === props.selected ? 'true' : 'false'}
                data-row={row.index}
                tabindex={-1}
                onClick={() => props.onPick(row)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') props.onPick(row);
                }}
                class={[
                  'flex cursor-pointer flex-col gap-0.5 border-b border-neutral-100 px-2 py-1 text-xs last:border-b-0 dark:border-neutral-900',
                  row.index === props.selected
                    ? 'bg-blue-50 dark:bg-blue-950'
                    : 'hover:bg-neutral-100 dark:hover:bg-neutral-900',
                ]}
              >
                <span class="flex items-center justify-between gap-2">
                  <span class="font-medium tabular-nums">#{row.index}</span>
                  <span class="flex gap-1">
                    <LabelPill name="VRU" on={row.VRU} />
                    <LabelPill name="BICYCLE" on={row.BICYCLE} />
                  </span>
                </span>
                <span class="tabular-nums text-neutral-600 dark:text-neutral-300">
                  {row.OCC_HOUR}:00 · {row.OCC_DOW} · {row.OCC_MONTH}
                </span>
                <span class="tabular-nums text-neutral-500 dark:text-neutral-400">
                  {row.LAT_WGS84.toFixed(5)}, {row.LONG_WGS84.toFixed(5)}
                </span>
              </div>
            )}
          </For>
        </Show>
      </div>
    </div>
  );
};

export default RowTable;
