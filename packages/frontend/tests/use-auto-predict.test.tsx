import { afterAll, afterEach, beforeAll, beforeEach, expect, rs, test } from '@rstest/core';
import { cleanup, render, screen } from '@solidjs/testing-library';
import { Errored } from '@solidjs/web';
import { QueryClient, QueryClientProvider } from '@tanstack/solid-query';
import { HttpResponse, http } from 'msw';
import { setupServer } from 'msw/node';
import { createSignal } from 'solid-js';
import type { ComparisonRequest, DecisionBatch } from '../src/api/model';
import { PREDICT_COOLDOWN_MS, useAutoPredict } from '../src/lib/use-auto-predict';

/**
 * The auto-run seam: inputs in, one throttled request out, the newest batch shown.
 *
 * The network is the only thing faked (MSW on the wire), so the body posted and the
 * URL stay real. Time is faked too, because the cooldown is the behaviour under test.
 */

const row = (hour: number): ComparisonRequest => ({
  OCC_HOUR: hour,
  OCC_DOW: 'Wednesday',
  OCC_MONTH: 'September',
  LAT_WGS84: 43.6532,
  LONG_WGS84: -79.3832,
});

const batch = (hour: number): DecisionBatch => ({
  decisions: [{ decision: 'VRU', probability: 0.72, threshold: 0.4, model: `model-${hour}` }],
});

let bodies: ComparisonRequest[] = [];
let gate: Promise<void> | null = null;
/** Requests after this many are held open, so a test can look at the in-flight panel. */
let gateAfter = 0;

const server = setupServer(
  http.post('*/api/decisions/all', async ({ request }) => {
    const body = (await request.json()) as ComparisonRequest;
    bodies.push(body);
    if (gate && bodies.length > gateAfter) await gate;
    return HttpResponse.json(batch(body.OCC_HOUR));
  }),
);

beforeAll(() => server.listen({ onUnhandledRequest: 'error' }));
afterAll(() => server.close());

beforeEach(() => {
  bodies = [];
  gate = null;
  gateAfter = 0;
  rs.useFakeTimers();
});

afterEach(() => {
  cleanup();
  rs.useRealTimers();
});

const Probe = (props: { request: ComparisonRequest | null }) => {
  const result = useAutoPredict(() => props.request);

  const phase = () => {
    if (result.isError()) return 'error';
    const current = result.batch();
    if (current === null) return result.isFetching() ? 'predicting' : 'idle';
    const models = current.decisions.map((decision) => decision.model).join(',');
    return result.isFetching() ? `${models}+updating` : models;
  };

  return (
    <Errored fallback={(error) => <span data-testid="phase">{`threw: ${String(error())}`}</span>}>
      <span data-testid="phase">{phase()}</span>
    </Errored>
  );
};

const mount = (initial: ComparisonRequest | null) => {
  const [request, setRequest] = createSignal<ComparisonRequest | null>(initial);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  render(() => (
    <QueryClientProvider client={client}>
      <Probe request={request()} />
    </QueryClientProvider>
  ));

  return { setRequest };
};

/** Let pending promises and TanStack's notify batch settle without moving the clock. */
const flush = async () => {
  await rs.advanceTimersByTimeAsync(0);
};

test('the first valid row is sent immediately', async () => {
  mount(row(8));

  await flush();

  expect(bodies).toHaveLength(1);
  expect(bodies[0]).toEqual(row(8));
  expect(screen.getByTestId('phase')).toHaveTextContent('model-8');
});

test('changes inside the cooldown are coalesced into one trailing request with the newest row', async () => {
  const { setRequest } = mount(row(8));
  await flush();

  setRequest(row(9));
  setRequest(row(10));
  await flush();
  expect(bodies).toHaveLength(1);

  await rs.advanceTimersByTimeAsync(PREDICT_COOLDOWN_MS);

  expect(bodies).toHaveLength(2);
  expect(bodies[1]).toEqual(row(10));
  expect(screen.getByTestId('phase')).toHaveTextContent('model-10');
});

test('a row equal to the one already sent is not re-sent', async () => {
  const { setRequest } = mount(row(8));
  await flush();

  setRequest({ ...row(8) });
  await rs.advanceTimersByTimeAsync(PREDICT_COOLDOWN_MS);

  expect(bodies).toHaveLength(1);
});

test('a row changed mid-flight is sent once that request settles, and only the newest', async () => {
  const { setRequest } = mount(row(8));
  await flush();
  expect(bodies).toHaveLength(1);

  // Hold the second request open so the panel can be read mid-flight.
  let release = () => undefined;
  gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  gateAfter = 1;

  setRequest(row(9));
  setRequest(row(10));
  await rs.advanceTimersByTimeAsync(PREDICT_COOLDOWN_MS);

  // One request, carrying the newest row, and the previous batch still on screen.
  expect(bodies).toHaveLength(2);
  expect(bodies[1]).toEqual(row(10));
  expect(screen.getByTestId('phase')).toHaveTextContent('model-8+updating');

  gate = null;
  release();
  await flush();

  expect(bodies).toHaveLength(2);
  expect(screen.getByTestId('phase')).toHaveTextContent('model-10');
});

test('no row sends nothing', async () => {
  mount(null);

  await rs.advanceTimersByTimeAsync(PREDICT_COOLDOWN_MS);

  expect(bodies).toHaveLength(0);
  expect(screen.getByTestId('phase')).toHaveTextContent('idle');
});
