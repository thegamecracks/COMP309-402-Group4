import { Errored } from '@solidjs/web';
import { createMemo, createSignal, For, Show } from 'solid-js';
import { useListModels, useListNodes, useListTestRows } from './api';
import type { HTTPValidationError, SampleRow } from './api/model';
import CompareTable from './components/CompareTable';
import ErrorLine from './components/ErrorLine';
import ExpectedAnswer from './components/ExpectedAnswer';
import Field from './components/Field';
import MapPicker from './components/MapPicker';
import RequestPreview from './components/RequestPreview';
import ResultCard from './components/ResultCard';
import RowDrawer from './components/RowDrawer';
import ScopeWarning from './components/ScopeWarning';
import StatusPill from './components/StatusPill';
import ThemeSwitch from './components/ThemeSwitch';
import { parseErrorBody } from './lib/api';
import { rowFor } from './lib/decision';
import {
  buildRequest,
  createHourFormatter,
  DAYS,
  type Day,
  HOURS_PER_DAY,
  inBounds,
  type LatLng,
  MONTHS,
  type Month,
  parseFrom,
} from './lib/features';
import { rowMatches } from './lib/rows';
import { useAutoPredict } from './lib/use-auto-predict';
import './App.css';

/**
 * The generated client throws Axios errors, so the message can be in the
 * pending `{"errors": ...}` envelope, FastAPI's current `{"detail": [...]}`
 * shape, or only on the error itself.
 */
const errorMessage = (error: unknown): string => {
  const body = (error as { response?: { data?: unknown } }).response?.data;
  const fields = Object.entries(parseErrorBody(body));
  if (fields.length > 0) return fields.map(([field, message]) => `${field}: ${message}`).join('; ');
  const detail = (body as HTTPValidationError | undefined)?.detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((item) => `${item.loc.join('.')}: ${item.msg}`).join('; ');
  }
  return error instanceof Error ? error.message : 'Something went wrong';
};

/** A ring that spins while a request is in flight, sized to the text beside it. */
const Spinner = () => (
  <span
    class="inline-block size-3 animate-spin rounded-full border-2 border-neutral-400 border-t-transparent dark:border-neutral-500"
    aria-hidden="true"
  />
);

const App = () => {
  const [hour, setHour] = createSignal(12);
  const [dow, setDow] = createSignal<Day>(DAYS[0]);
  const [month, setMonth] = createSignal<Month>(MONTHS[0]);
  const [selectedModel, setSelectedModel] = createSignal<string | null>(null);
  const [node, setNode] = createSignal<LatLng | null>(null);
  const [selectedRow, setSelectedRow] = createSignal<number | null>(null);
  // Open where there is room beside the map, collapsed where the drawer would cover it.
  const [drawerOpen, setDrawerOpen] = createSignal(window.innerWidth >= 1024);

  // Built once per mount: the formatter is a constant, and constructing it on
  // every slider step would be the expensive part of the label.
  const clock = createMemo(() => createHourFormatter());

  // The manifest is ordered by test average precision within each label, so the
  // first entry is the best-scoring candidate and needs no default to name it.
  const models = useListModels({ query: { retry: false } });
  const candidates = createMemo(() => models.data?.data.models ?? []);
  const model = createMemo(() => selectedModel() ?? candidates()[0]?.id ?? null);

  // The snap nodes and the trained box arrive together, both read from the bundle the
  // API serves, so the map's region and the rule a post is validated against cannot
  // disagree. Nothing is drawn and no click is accepted until they land.
  const mapData = useListNodes({ query: { retry: false } });
  const nodes = createMemo(() => mapData.data?.data.nodes ?? []);
  const bounds = createMemo(() => mapData.data?.data.bounds ?? null);

  // Fetched on mount rather than on open, so the drawer has something to show the first
  // time it is opened. The data is read only once the query has settled: this binding
  // suspends on a pending read and throws on an errored one, which the drawer reports.
  const rowData = useListTestRows({ query: { retry: false } });
  const rows = createMemo(() => (rowData.isPending || rowData.isError ? [] : rowData.data.data.rows));
  const rowCaption = createMemo(() => {
    if (rowData.isPending || rowData.isError) return 'Held-out test rows';
    const split = rowData.data.data.test;
    return `${rows().length} of ${split.rows} held-out rows · sha256 ${split.sha256.slice(0, 8)}`;
  });

  /** The row the inputs were last filled from, or null once they have been edited. */
  const row = createMemo(() => {
    const index = selectedRow();
    return index === null ? null : (rows().find((candidate) => candidate.index === index) ?? null);
  });

  /**
   * Fill the form from a held-out row.
   *
   * Every input is set, so the request the client already sends on any change is that
   * row: the coordinates are the row's own rather than a snapped node, because snapping
   * would move the prediction off the row the labels describe.
   */
  const pickRow = (picked: SampleRow) => {
    setSelectedRow(picked.index);
    setHour(picked.OCC_HOUR);
    setDow(parseFrom(DAYS, picked.OCC_DOW));
    setMonth(parseFrom(MONTHS, picked.OCC_MONTH));
    setNode({ lat: picked.LAT_WGS84, lng: picked.LONG_WGS84 });
  };

  /** A point picked on the map, which is a row of its own rather than the row last filled. */
  const pickPoint = (point: LatLng) => {
    setSelectedRow(null);
    setNode(point);
  };

  /** A selection the model can be used on: picked, and inside the trained bounds. */
  const inScope = () => {
    const point = node();
    const box = bounds();
    return point !== null && box !== null && inBounds(point, box);
  };

  /**
   * The row every request is for, or null until one is valid. Every input feeds it, so
   * a change here is the only thing that sends a request.
   */
  const request = createMemo(() => {
    const point = node();
    if (point === null || !inScope()) return null;
    return buildRequest(hour(), dow(), month(), point);
  });

  const result = useAutoPredict(request);
  const batch = result.batch;
  const updating = () => result.isFetching() && batch() !== null;

  // The candidate the panel answers for, and its decision from the batch already on
  // screen: switching candidates sends no request, so the card and the table cannot
  // disagree about the row.
  const candidate = createMemo(() => candidates().find((entry) => entry.id === model()) ?? null);
  const decision = createMemo(() => {
    const current = batch();
    return current === null ? null : (rowFor(current.decisions, model())?.decision ?? null);
  });

  /**
   * The row whose labels are the expected answer, or null once the inputs have moved off
   * it. Every edit clears the selection, so this is the second guard: a row is never
   * compared against a request it did not produce.
   */
  const expected = createMemo(() => {
    const current = row();
    const sent = request();
    return current !== null && sent !== null && rowMatches(current, sent) ? current : null;
  });

  const locationText = () => {
    const point = node();
    if (!point) return 'Click inside the blue box to pick an intersection';
    const coords = `${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`;
    const box = bounds();
    return box !== null && inBounds(point, box) ? `Coordinates: ${coords}` : `Selected point: ${coords}`;
  };

  const requestJson = () => {
    const row = request();
    return row ? JSON.stringify({ ...row, model: model() }) : '';
  };

  return (
    <div class="flex h-screen flex-col">
      <header class="flex items-center justify-between border-b border-neutral-200 px-4 py-2 dark:border-neutral-800">
        <h1 class="text-sm font-semibold">Toronto collision: vulnerable road user classifier</h1>
        <div class="flex items-center gap-3">
          <StatusPill model={model()} online={!models.isError} />
          <ThemeSwitch />
        </div>
      </header>
      <div class="flex min-h-0 flex-1">
        <div class="relative min-w-0 flex-1">
          <MapPicker nodes={nodes()} bounds={bounds()} selected={node()} onPick={pickPoint} />
          <RowDrawer
            open={drawerOpen()}
            onToggle={setDrawerOpen}
            rows={rows()}
            loading={rowData.isPending}
            error={rowData.isError ? errorMessage(rowData.error) : null}
            caption={rowCaption()}
            selected={selectedRow()}
            onPick={pickRow}
          />
        </div>
        <aside class="flex w-80 shrink-0 flex-col gap-3 overflow-y-auto border-l border-neutral-200 p-4 dark:border-neutral-800">
          <Show when={expected()}>
            {(picked) => <ExpectedAnswer row={picked()} label={candidate()?.label ?? null} decision={decision()} />}
          </Show>
          <Show when={candidates().length > 0}>
            <Field label="Candidate">
              <select class="input" value={model() ?? ''} onChange={(e) => setSelectedModel(e.currentTarget.value)}>
                <For each={candidates()}>{(candidate) => <option value={candidate.id}>{candidate.id}</option>}</For>
              </select>
            </Field>
          </Show>
          <Field label="Hour">
            <span class="flex items-center gap-2">
              <span class="w-14 whitespace-nowrap text-right tabular-nums">{clock().formatHour(hour())}</span>
              <input
                type="range"
                min="0"
                max={HOURS_PER_DAY - 1}
                step="1"
                value={hour()}
                aria-valuetext={clock().formatHour(hour())}
                onInput={(e) => {
                  setSelectedRow(null);
                  setHour(e.currentTarget.valueAsNumber);
                }}
              />
            </span>
          </Field>
          <Field label="Day">
            <select
              class="input"
              value={dow()}
              onChange={(e) => {
                setSelectedRow(null);
                setDow(parseFrom(DAYS, e.currentTarget.value));
              }}
            >
              <For each={DAYS}>{(day) => <option value={day}>{day}</option>}</For>
            </select>
          </Field>
          <Field label="Month">
            <select
              class="input"
              value={month()}
              onChange={(e) => {
                setSelectedRow(null);
                setMonth(parseFrom(MONTHS, e.currentTarget.value));
              }}
            >
              <For each={MONTHS}>{(m) => <option value={m}>{m}</option>}</For>
            </select>
          </Field>
          <p class="text-xs text-neutral-500 dark:text-neutral-400">{locationText()}</p>
          <ScopeWarning point={node()} bounds={bounds()} />
          {/* A failed query throws from TanStack's own projection, so the results region
              needs an error boundary even though every read below is guarded. */}
          <Errored fallback={(error) => <ErrorLine message={errorMessage(error())} />}>
            <Show when={request()}>
              <div
                class={['flex flex-col gap-3', { 'opacity-60': updating() }]}
                aria-busy={updating() ? 'true' : 'false'}
              >
                <Show when={result.isFetching()}>
                  <p class="flex items-center gap-2 text-xs text-neutral-500 dark:text-neutral-400">
                    <Spinner />
                    {batch() === null ? 'Predicting…' : 'Updating…'}
                  </p>
                </Show>
                <Show when={batch()}>
                  {(current) => (
                    <div aria-live="polite" class="flex flex-col gap-3">
                      <ResultCard row={rowFor(current().decisions, model())} />
                      <CompareTable decisions={current().decisions} candidates={candidates()} row={expected()} />
                    </div>
                  )}
                </Show>
                <Show when={result.isError()}>
                  <ErrorLine message={errorMessage(result.error())} />
                </Show>
              </div>
            </Show>
          </Errored>
          <Show when={requestJson()}>
            <RequestPreview json={requestJson()} />
          </Show>
          <ErrorLine message={mapData.isError ? errorMessage(mapData.error) : null} />
        </aside>
      </div>
    </div>
  );
};

export default App;
