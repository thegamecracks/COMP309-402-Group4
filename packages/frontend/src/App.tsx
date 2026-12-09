import { createMemo, createSignal, For, onSettled, Show } from 'solid-js';
import { useListModels, useMakeDecisionWithAllModels, useMakeDecisionWithModel } from './api';
import type { HTTPValidationError } from './api/model';
import CompareTable from './components/CompareTable';
import ErrorLine from './components/ErrorLine';
import Field from './components/Field';
import MapPicker from './components/MapPicker';
import RequestPreview from './components/RequestPreview';
import ResultCard from './components/ResultCard';
import ScopeWarning from './components/ScopeWarning';
import StatusPill from './components/StatusPill';
import ThemeSwitch from './components/ThemeSwitch';
import { getNodes, parseAllDecisions, parseErrorBody, parseModels } from './lib/api';
import {
  buildRequest,
  DAYS,
  type Day,
  HOURS_PER_DAY,
  inBounds,
  type LatLng,
  MONTHS,
  type Month,
  parseFrom,
} from './lib/features';
import { asCompareFailed, asFailed, type CompareState, IDLE, isBusy, type PredictState } from './lib/predict-state';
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

/**
 * The scaffold ignores the candidate; `best` is the winner's documented file
 * name until the manifest's `default` arrives through `/api/models`.
 */
const FALLBACK_MODEL = 'best';

const App = () => {
  const [hour, setHour] = createSignal(12);
  const [dow, setDow] = createSignal<Day>(DAYS[0]);
  const [month, setMonth] = createSignal<Month>(MONTHS[0]);
  const [nodes, setNodes] = createSignal<LatLng[]>([]);
  const [selectedModel, setSelectedModel] = createSignal<string | null>(null);
  const [node, setNode] = createSignal<LatLng | null>(null);

  // `/api/models` is the generated route; its payload is still the scaffold's
  // `null`, so `parseModels` is the speculative bridge to the pending registry.
  const models = useListModels(undefined, { query: { retry: false } });
  const registry = createMemo(() => parseModels(models.data?.data));
  const candidates = createMemo(() => registry()?.models ?? []);
  const model = createMemo(() => selectedModel() ?? registry()?.default ?? null);

  const modelForRequest = () => model() ?? FALLBACK_MODEL;

  const decision = useMakeDecisionWithModel();
  const compare = useMakeDecisionWithAllModels();
  const predictState = createMemo<PredictState>(() => {
    if (decision.isPending) return { kind: 'busy' };
    if (decision.isError) return { kind: 'failed', message: errorMessage(decision.error) };
    const result = decision.data?.data;
    return result ? { kind: 'done', result } : IDLE;
  });
  const compareState = createMemo<CompareState>(() => {
    if (compare.isPending) return { kind: 'busy' };
    if (compare.isError) return { kind: 'failed', message: errorMessage(compare.error) };
    const decisions = parseAllDecisions(compare.data?.data);
    return decisions ? { kind: 'done', decisions } : { kind: 'idle' };
  });
  const busy = () => isBusy(predictState()) || isBusy(compareState());

  onSettled(() => {
    // `/nodes` has no generated route yet; `getNodes` is the speculative client.
    getNodes()
      .then(setNodes)
      .catch(() => setNodes([]));
  });

  /** A selection the model can be used on: picked, and inside the trained bounds. */
  const inScope = () => {
    const point = node();
    return point !== null && inBounds(point);
  };

  const locationText = () => {
    const point = node();
    if (!point) return 'Click inside the blue box to pick an intersection';
    const coords = `${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`;
    return inBounds(point) ? `Coordinates: ${coords}` : `Selected point: ${coords}`;
  };

  const requestJson = () => {
    const point = node();
    return point ? JSON.stringify(Object.values(buildRequest(hour(), dow(), month(), point))) : '';
  };

  const submit = () => {
    const point = node();
    if (!point || !inScope() || busy()) return;
    // One result at a time: a stale compare table would sit beside the new row.
    compare.reset();
    // The scaffold takes `list[object]`; when the pending contract's flat
    // object lands, Orval's body type changes and this drops the list wrap.
    decision.mutate({
      data: Object.values(buildRequest(hour(), dow(), month(), point)),
      params: { model: modelForRequest() },
    });
  };

  const compareAll = () => {
    const point = node();
    if (!point || !inScope() || busy()) return;
    decision.reset();
    compare.mutate({ data: Object.values(buildRequest(hour(), dow(), month(), point)) });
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
        <div class="min-w-0 flex-1">
          <MapPicker
            nodes={nodes()}
            selected={node()}
            onPick={(picked) => {
              setNode(picked);
              decision.reset();
              compare.reset();
            }}
          />
        </div>
        <aside class="flex w-80 shrink-0 flex-col gap-3 border-l border-neutral-200 p-4 dark:border-neutral-800">
          <Show when={candidates().length > 0}>
            <Field label="Candidate">
              <select class="input" value={model() ?? ''} onChange={(e) => setSelectedModel(e.currentTarget.value)}>
                <For each={candidates()}>{(candidate) => <option value={candidate.id}>{candidate.label}</option>}</For>
              </select>
            </Field>
          </Show>
          <Field label="Hour">
            <span class="flex items-center gap-2">
              <span class="w-7 text-right tabular-nums">{hour()}</span>
              <input
                type="range"
                min="0"
                max={HOURS_PER_DAY - 1}
                step="1"
                value={hour()}
                onInput={(e) => setHour(e.currentTarget.valueAsNumber)}
              />
            </span>
          </Field>
          <Field label="Day">
            <select class="input" value={dow()} onChange={(e) => setDow(parseFrom(DAYS, e.currentTarget.value))}>
              <For each={DAYS}>{(day) => <option value={day}>{day}</option>}</For>
            </select>
          </Field>
          <Field label="Month">
            <select class="input" value={month()} onChange={(e) => setMonth(parseFrom(MONTHS, e.currentTarget.value))}>
              <For each={MONTHS}>{(m) => <option value={m}>{m}</option>}</For>
            </select>
          </Field>
          <p class="text-xs text-neutral-500 dark:text-neutral-400">{locationText()}</p>
          <ScopeWarning point={node()} />
          <button
            type="button"
            class="rounded-md bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-40"
            disabled={!inScope() || busy()}
            onClick={submit}
          >
            {isBusy(predictState()) ? 'Predicting…' : 'Predict'}
          </button>
          <button
            type="button"
            class="rounded-md border border-neutral-300 px-3 py-2 text-sm font-medium hover:bg-neutral-100 disabled:cursor-not-allowed disabled:opacity-40 dark:border-neutral-700 dark:hover:bg-neutral-800"
            disabled={!inScope() || busy()}
            onClick={compareAll}
          >
            {isBusy(compareState()) ? 'Comparing…' : 'Compare all'}
          </button>
          <ResultCard state={predictState()} />
          <CompareTable state={compareState()} candidates={candidates()} />
          <ErrorLine message={asFailed(predictState())?.message ?? null} />
          <ErrorLine message={asCompareFailed(compareState())?.message ?? null} />
          <Show when={requestJson()}>
            <RequestPreview json={requestJson()} />
          </Show>
        </aside>
      </div>
    </div>
  );
};

export default App;
