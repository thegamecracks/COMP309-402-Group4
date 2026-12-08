import { createSignal, For, onSettled, Show } from 'solid-js';
import ErrorLine from './components/ErrorLine';
import Field from './components/Field';
import MapPicker from './components/MapPicker';
import RequestPreview from './components/RequestPreview';
import ResultCard from './components/ResultCard';
import ScopeWarning from './components/ScopeWarning';
import StatusPill from './components/StatusPill';
import ThemeSwitch from './components/ThemeSwitch';
import { ApiError, getHealth, getNodes, predict } from './lib/api';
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
import { IDLE, isBusy, type PredictState } from './lib/predict-state';
import './App.css';

const App = () => {
  const [hour, setHour] = createSignal(12);
  const [dow, setDow] = createSignal<Day>(DAYS[0]);
  const [month, setMonth] = createSignal<Month>(MONTHS[0]);
  const [nodes, setNodes] = createSignal<LatLng[]>([]);
  const [model, setModel] = createSignal<string | null>(null);
  const [node, setNode] = createSignal<LatLng | null>(null);
  const [predictState, setPredictState] = createSignal<PredictState>(IDLE);

  onSettled(() => {
    Promise.allSettled([getHealth(), getNodes()]).then(([health, snapNodes]) => {
      if (snapNodes.status === 'fulfilled') setNodes(snapNodes.value);
      if (health.status === 'fulfilled') setModel(health.value.model);
    });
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
    return point ? JSON.stringify(buildRequest(hour(), dow(), month(), point)) : '';
  };

  const submit = async () => {
    const point = node();
    if (!point || !inScope() || isBusy(predictState())) return;
    setPredictState({ kind: 'busy' });
    try {
      const result = await predict(buildRequest(hour(), dow(), month(), point));
      setPredictState({ kind: 'done', result });
    } catch (err) {
      const fieldErrors =
        err instanceof ApiError
          ? Object.entries(err.fields)
              .map(([field, message]) => `${field}: ${message}`)
              .join('; ')
          : '';
      setPredictState({
        kind: 'failed',
        message: fieldErrors || (err instanceof ApiError ? err.message : 'Something went wrong'),
      });
    }
  };

  return (
    <div class="flex h-screen flex-col">
      <header class="flex items-center justify-between border-b border-neutral-200 px-4 py-2 dark:border-neutral-800">
        <h1 class="text-sm font-semibold">Toronto collision: vulnerable road user classifier</h1>
        <div class="flex items-center gap-3">
          <StatusPill model={model()} />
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
              setPredictState(IDLE);
            }}
          />
        </div>
        <aside class="flex w-80 shrink-0 flex-col gap-3 border-l border-neutral-200 p-4 dark:border-neutral-800">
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
            disabled={!inScope() || isBusy(predictState())}
            onClick={submit}
          >
            {isBusy(predictState()) ? 'Predicting…' : 'Predict'}
          </button>
          <ResultCard state={predictState()} />
          <ErrorLine state={predictState()} />
          <Show when={requestJson()}>
            <RequestPreview json={requestJson()} />
          </Show>
        </aside>
      </div>
    </div>
  );
};

export default App;
