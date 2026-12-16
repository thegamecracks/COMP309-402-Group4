import { Errored } from '@solidjs/web';
import { createMemo, createSignal, For, Show } from 'solid-js';
import { useListModels, useListNodes, useListTestRows } from './api';
import type { HTTPValidationError, SampleRow } from './api/model';
import ErrorLine from './components/ErrorLine';
import Field from './components/Field';
import MapPicker from './components/MapPicker';
import ModelCard from './components/ModelCard';
import RequestPreview from './components/RequestPreview';
import RowDrawer from './components/RowDrawer';
import ScopeWarning from './components/ScopeWarning';
import StatusPill from './components/StatusPill';
import ThemeSwitch from './components/ThemeSwitch';
import { parseErrorBody } from './lib/api';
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
import { snapNode } from './lib/snap';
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
  const [raw, setRaw] = createSignal<LatLng | null>(null);
  /** Whether the current point came from a map click and may snap; test rows stay raw. */
  const [snapEligible, setSnapEligible] = createSignal(false);
  const [snapping, setSnapping] = createSignal(true);
  const [selectedRow, setSelectedRow] = createSignal<number | null>(null);
  // Open where there is room beside the map, collapsed where the drawer would cover it.
  const [drawerOpen, setDrawerOpen] = createSignal(window.innerWidth >= 1024);

  // Built once per mount: the formatter is a constant, and constructing it on
  // every slider step would be the expensive part of the label.
  const clock = createMemo(() => createHourFormatter());

  // The manifest is ordered by test average precision within each label, so the
  // first entry is the top-ranked VRU candidate; there is no manual selector, so the
  // header and request preview use it while the model card shows every candidate.
  const models = useListModels({ query: { retry: false } });
  const candidates = createMemo(() => (models.isPending || models.isError ? [] : models.data.data.models));
  const model = createMemo(() => candidates()[0]?.id ?? null);

  // The snap nodes and the trained box arrive together, both read from the bundle the
  // API serves, so the map's region and the rule a post is validated against cannot
  // disagree. Nothing is drawn and no click is accepted until they land.
  const mapData = useListNodes({ query: { retry: false } });
  const nodes = createMemo(() => (mapData.isPending || mapData.isError ? [] : mapData.data.data.nodes));
  const bounds = createMemo(() => (mapData.isPending || mapData.isError ? null : mapData.data.data.bounds));

  const nodesAvailable = createMemo(() => nodes().length > 0 && bounds() !== null);

  // The nearest node the API receives for the selected raw click, or null when snapping
  // is off, the point is a test row, or the click is outside the trained box.
  const snapTarget = createMemo(() => {
    const point = raw();
    if (point === null || !snapEligible() || !snapping()) return null;
    const box = bounds();
    if (box === null) return null;
    return snapNode(nodes(), box, point, true);
  });

  // The point the API receives: the snap node when there is one, otherwise the raw point.
  const supplied = createMemo(() => snapTarget() ?? raw());

  // Fetched on mount rather than on open, so the drawer has something to show the first
  // time it is opened. The data is read only once the query has settled: this binding
  // suspends on a pending read and throws on an errored one, which the drawer reports.
  const rowData = useListTestRows({ query: { retry: false } });
  const rows = createMemo(() => (rowData.isPending || rowData.isError ? [] : rowData.data.data.rows));
  const rowCaption = createMemo(() => {
    if (rowData.isPending || rowData.isError) return 'Test rows';
    const split = rowData.data.data.test;
    return `${rows().length} of ${split.rows} test rows · sha256 ${split.sha256.slice(0, 8)}`;
  });

  /** The row the inputs were last filled from, or null once they have been edited. */
  const row = createMemo(() => {
    const index = selectedRow();
    return index === null ? null : (rows().find((candidate) => candidate.index === index) ?? null);
  });

  /**
   * Fill the form from a test row.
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
    setRaw({ lat: picked.LAT_WGS84, lng: picked.LONG_WGS84 });
    setSnapEligible(false);
  };

  /** A point picked on the map, which is a row of its own rather than the row last filled. */
  const pickPoint = (point: LatLng) => {
    setSelectedRow(null);
    setRaw(point);
    setSnapEligible(true);
  };

  /** A selection the model can be used on: picked, and inside the trained bounds. */
  const inScope = () => {
    const point = supplied();
    const box = bounds();
    return point !== null && box !== null && inBounds(point, box);
  };

  /**
   * The row every request is for, or null until one is valid. Every input feeds it, so
   * a change here is the only thing that sends a request.
   */
  const request = createMemo(() => {
    const point = supplied();
    if (point === null || !inScope()) return null;
    return buildRequest(hour(), dow(), month(), point);
  });

  const result = useAutoPredict(request);
  const batch = result.batch;
  const updating = () => result.isFetching() && batch() !== null;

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

  const formatPoint = (point: LatLng) => `${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`;

  const locationText = () => {
    const point = raw();
    if (!point) return 'Click inside the blue box to pick an intersection';
    const box = bounds();
    if (box === null || !inBounds(point, box)) return `Selected point: ${formatPoint(point)}`;
    const target = snapTarget();
    if (target !== null && (target.lat !== point.lat || target.lng !== point.lng)) {
      return `Coordinates: ${formatPoint(point)} (nearest: ${formatPoint(target)})`;
    }
    return `Coordinates: ${formatPoint(point)}`;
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
          <MapPicker
            nodes={nodes()}
            bounds={bounds()}
            selected={raw()}
            snapNode={snapTarget()}
            snapping={snapping()}
            onPick={pickPoint}
          />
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
          <div class="pointer-events-none absolute inset-y-0 right-0 z-1000 flex w-[36rem] max-w-[calc(100vw-1rem)] flex-col justify-between gap-2 p-2">
            <div class="flex items-start justify-end gap-2">
              <section
                aria-label="Map legend"
                class="pointer-events-auto flex shrink-0 flex-col gap-2 rounded-md border border-neutral-300 bg-white/95 p-3 shadow-lg dark:border-neutral-700 dark:bg-neutral-900/95"
              >
                <h2 class="text-xs font-semibold">Legend</h2>
                <ul class="flex flex-col gap-1.5 text-xs text-neutral-600 dark:text-neutral-400">
                  <li class="flex items-center gap-2">
                    <span class="flex size-4 shrink-0 items-center justify-center">
                      <span class="size-1.5 rounded-full bg-[#6b7280]/55" />
                    </span>
                    Training intersections
                  </li>
                  <li class="flex items-center gap-2">
                    <span class="flex size-4 shrink-0 items-center justify-center">
                      <span class="size-3.5 rounded-full border-2 border-[#2563eb] bg-white" />
                    </span>
                    Point sent to API
                  </li>
                  <li class="flex items-center gap-2">
                    <span class="flex size-4 shrink-0 items-center justify-center">
                      <span class="map-pin-dot block" />
                    </span>
                    Raw click
                  </li>
                </ul>
              </section>
              <section
                aria-label="Inputs"
                class="pointer-events-auto flex max-h-[45vh] w-80 max-w-full flex-col gap-3 overflow-y-auto rounded-md border border-neutral-300 bg-white/95 p-3 shadow-lg dark:border-neutral-700 dark:bg-neutral-900/95"
              >
                <Show when={result.isFetching()}>
                  <p class="flex items-center gap-2 text-xs text-neutral-500 dark:text-neutral-400">
                    <Spinner />
                    {batch() === null ? 'Predicting…' : 'Updating…'}
                  </p>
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
                <label class="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={nodesAvailable() && snapping()}
                    disabled={!nodesAvailable()}
                    onChange={(e) => setSnapping(e.currentTarget.checked)}
                  />
                  <span>Snap to nearest intersection</span>
                </label>
                <p class="text-xs text-neutral-500 dark:text-neutral-400">{locationText()}</p>
                <ScopeWarning point={supplied()} bounds={bounds()} />
                <ErrorLine message={mapData.isError ? errorMessage(mapData.error) : null} />
                <Show when={requestJson()}>
                  <RequestPreview json={requestJson()} />
                </Show>
              </section>
            </div>
            {/* A failed query throws from TanStack's own projection, so the model card
              needs an error boundary even though every read below is guarded. */}
            <Errored
              fallback={(error) => (
                <div class="pointer-events-auto rounded-md border border-neutral-300 bg-white/95 p-3 shadow-lg dark:border-neutral-700 dark:bg-neutral-900/95">
                  <ErrorLine message={errorMessage(error())} />
                </div>
              )}
            >
              <ModelCard
                candidates={candidates()}
                decisions={batch()?.decisions ?? null}
                row={expected()}
                loadingModels={models.isPending}
                error={
                  models.isError ? errorMessage(models.error) : result.isError() ? errorMessage(result.error()) : null
                }
                updating={updating()}
              />
            </Errored>
          </div>
        </div>
      </div>
    </div>
  );
};

export default App;
