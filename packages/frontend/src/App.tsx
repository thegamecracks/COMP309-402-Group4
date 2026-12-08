import { createSignal, For, onSettled, Show } from 'solid-js';
import MapPicker from './components/MapPicker';
import { ApiError, getHealth, getNodes, type Prediction, predict } from './lib/api';
import { buildRequest, DAYS, type Day, type LatLng, MONTHS, type Month } from './lib/features';
import './App.css';

const App = () => {
  const [hour, setHour] = createSignal(12);
  const [dow, setDow] = createSignal<Day>(DAYS[0]);
  const [month, setMonth] = createSignal<Month>(MONTHS[0]);
  const [nodes, setNodes] = createSignal<LatLng[]>([]);
  const [model, setModel] = createSignal<string | null>(null);
  const [node, setNode] = createSignal<LatLng | null>(null);
  const [result, setResult] = createSignal<Prediction | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  const [busy, setBusy] = createSignal(false);

  onSettled(() => {
    Promise.allSettled([getHealth(), getNodes()]).then(([health, snapNodes]) => {
      if (snapNodes.status === 'fulfilled') setNodes(snapNodes.value);
      if (health.status === 'fulfilled') setModel(health.value.model);
    });
  });

  const locationText = () => {
    const point = node();
    return point
      ? `Snapped intersection: ${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`
      : 'Click the map to pick an intersection';
  };

  const requestJson = () => {
    const point = node();
    return point ? JSON.stringify(buildRequest(hour(), dow(), month(), point)) : '';
  };

  const submit = async () => {
    const point = node();
    if (!point) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await predict(buildRequest(hour(), dow(), month(), point)));
    } catch (err) {
      if (err instanceof ApiError) {
        const fieldErrors = Object.entries(err.fields)
          .map(([field, message]) => `${field}: ${message}`)
          .join('; ');
        setError(fieldErrors || err.message);
      } else {
        setError('Something went wrong');
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div class="flex h-screen flex-col">
      <header class="flex items-center justify-between border-b border-neutral-200 px-4 py-2">
        <h1 class="text-sm font-semibold">Toronto collision — vulnerable road user classifier</h1>
        <span class={model() ? 'text-xs text-neutral-500' : 'text-xs text-red-600'}>{model() ?? 'API offline'}</span>
      </header>
      <div class="flex min-h-0 flex-1">
        <div class="min-w-0 flex-1">
          <MapPicker
            nodes={nodes()}
            selected={node()}
            onPick={(picked) => {
              setNode(picked);
              setResult(null);
              setError(null);
            }}
          />
        </div>
        <aside class="flex w-80 shrink-0 flex-col gap-3 border-l border-neutral-200 p-4">
          <label class="flex items-center justify-between gap-2 text-sm">
            <span>Hour</span>
            <span class="flex items-center gap-2">
              <span class="w-7 text-right tabular-nums">{hour()}</span>
              <input
                type="range"
                min="0"
                max="23"
                step="1"
                value={hour()}
                onInput={(e) => setHour(e.currentTarget.valueAsNumber)}
              />
            </span>
          </label>
          <label class="flex items-center justify-between gap-2 text-sm">
            <span>Day</span>
            <select class="input" value={dow()} onChange={(e) => setDow(e.currentTarget.value as Day)}>
              <For each={DAYS}>{(day) => <option value={day}>{day}</option>}</For>
            </select>
          </label>
          <label class="flex items-center justify-between gap-2 text-sm">
            <span>Month</span>
            <select class="input" value={month()} onChange={(e) => setMonth(e.currentTarget.value as Month)}>
              <For each={MONTHS}>{(m) => <option value={m}>{m}</option>}</For>
            </select>
          </label>
          <p class="text-xs text-neutral-500">{locationText()}</p>
          <button
            type="button"
            class="rounded-md bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-40"
            disabled={!node() || busy()}
            onClick={submit}
          >
            {busy() ? 'Predicting…' : 'Predict'}
          </button>
          <Show when={result()} keyed>
            {(shown) => (
              <div class="rounded-md border border-neutral-200 p-3">
                <div class="text-sm font-semibold">{shown.prediction}</div>
                <div class="text-sm text-neutral-600">{(shown.probability * 100).toFixed(1)}% confidence</div>
              </div>
            )}
          </Show>
          <Show when={error()}>
            <p class="text-sm text-red-600">{error()}</p>
          </Show>
          <Show when={requestJson()}>
            <pre class="mt-auto overflow-x-auto rounded-md bg-neutral-100 p-2 text-[10px] leading-snug text-neutral-600">
              {requestJson()}
            </pre>
          </Show>
        </aside>
      </div>
    </div>
  );
};

export default App;
