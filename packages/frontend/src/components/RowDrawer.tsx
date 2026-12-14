import { createEffect, Show } from 'solid-js';
import type { SampleRow } from '../api/model';
import ErrorLine from './ErrorLine';
import RowTable from './RowTable';

interface RowDrawerProps {
  open: boolean;
  onToggle: (open: boolean) => void;
  /** The rows the artifact holds; empty until the request lands. */
  rows: readonly SampleRow[];
  loading: boolean;
  error: string | null;
  /** What the rows are: the split they came from and its digest. */
  caption: string;
  selected: number | null;
  onPick: (row: SampleRow) => void;
}

/**
 * The held-out rows, floating over the map's left edge.
 *
 * Floating rather than pushing the map: Leaflet measures its container once and would
 * keep drawing at the old width until the window resized, and the map is what the demo
 * points at. The container ignores pointer events so the map underneath still takes
 * clicks; only the toggle and the panel take them back.
 */
const RowDrawer = (props: RowDrawerProps) => {
  let panel: HTMLDivElement | undefined;
  // Set by the toggle, so the list takes focus when a reader opens it but not when the
  // drawer is open at load. A plain flag rather than a signal: nothing renders from it.
  let focusNext = false;

  createEffect(
    () => props.open,
    (open) => {
      if (!open || !focusNext) return;
      focusNext = false;
      panel?.querySelector<HTMLElement>('[role="listbox"]')?.focus();
    },
  );

  const toggle = () => {
    focusNext = !props.open;
    props.onToggle(!props.open);
  };

  return (
    <div class="pointer-events-none absolute inset-y-0 left-0 z-1000 flex w-80 flex-col gap-2 p-2">
      <button
        type="button"
        aria-expanded={props.open ? 'true' : 'false'}
        aria-controls="test-rows"
        onClick={toggle}
        class="pointer-events-auto w-fit rounded-md border border-neutral-300 bg-white/90 px-2 py-1 text-xs font-medium shadow-sm dark:border-neutral-700 dark:bg-neutral-900/90"
      >
        {props.open ? '◀' : '▶'} Test rows
      </button>
      <Show when={props.open}>
        {/* biome-ignore lint/a11y/noStaticElementInteractions: Escape is a shortcut on the
            panel, which the toggle moves focus into; the listbox and its rows carry the roles. */}
        <div
          id="test-rows"
          ref={(node) => (panel = node)}
          onKeyDown={(event) => {
            if (event.key === 'Escape') props.onToggle(false);
          }}
          class="pointer-events-auto flex min-h-0 flex-1 flex-col gap-2 rounded-md border border-neutral-300 bg-white/95 p-2 shadow-lg dark:border-neutral-700 dark:bg-neutral-900/95"
        >
          <p class="text-[11px] text-neutral-500 dark:text-neutral-400">{props.caption}</p>
          <Show
            when={!props.loading}
            fallback={<p class="text-xs text-neutral-500 dark:text-neutral-400">Loading rows…</p>}
          >
            <Show
              when={props.error}
              fallback={<RowTable rows={props.rows} selected={props.selected} onPick={props.onPick} />}
            >
              {(message) => <ErrorLine message={message()} />}
            </Show>
          </Show>
        </div>
      </Show>
    </div>
  );
};

export default RowDrawer;
