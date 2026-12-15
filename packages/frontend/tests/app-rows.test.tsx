import { afterAll, afterEach, beforeAll, expect, test } from '@rstest/core';
import { cleanup, render, screen, waitFor, within } from '@solidjs/testing-library';
import { QueryClient, QueryClientProvider } from '@tanstack/solid-query';
import { HttpResponse, http } from 'msw';
import { setupServer } from 'msw/node';
import App from '../src/App';

/**
 * The held-out row seam, end to end through the app: a click on a listed row fills the
 * form, the client posts that row, and the panel shows the row's label beside the answer.
 *
 * Only the network is faked, so the request body is the real one and the comparison is
 * the client's own.
 */

const SHA256 = 'f'.repeat(64);

const MANIFEST = {
  test: {
    rows: 69983,
    sha256: SHA256,
    labels: {
      VRU: { positives: 3196, rate: 0.045668 },
      BICYCLE: { positives: 1314, rate: 0.018776 },
    },
  },
  models: [
    {
      id: 'vru-logistic_regression-smote',
      label: 'VRU',
      algorithm: 'logistic_regression',
      tier: 'smote',
      encoding: 'cyclic',
      threshold: 0.2,
      metrics: {
        precision: 0.5,
        recall: 0.5,
        f1: 0.5,
        average_precision: 0.5,
        average_precision_ci: { low: 0.4, high: 0.6 },
        roc_auc: 0.7,
      },
    },
  ],
};

const NODES = {
  nodes: [{ lat: 43.6660597051634, lng: -79.3850327474512 }],
  bounds: { south: 43.5864, north: 43.8531, west: -79.6392, east: -79.122 },
};

const ROWS = {
  test: MANIFEST.test,
  seed: 42,
  sampled: 2,
  rows: [
    {
      index: 340,
      OCC_HOUR: 20,
      OCC_DOW: 'Tuesday',
      OCC_MONTH: 'May',
      LAT_WGS84: 43.6660597051634,
      LONG_WGS84: -79.3850327474512,
      VRU: true,
      BICYCLE: true,
    },
    {
      index: 341,
      OCC_HOUR: 11,
      OCC_DOW: 'Saturday',
      OCC_MONTH: 'October',
      LAT_WGS84: 43.7028788545426,
      LONG_WGS84: -79.5037893471226,
      VRU: false,
      BICYCLE: false,
    },
  ],
};

/** Every row the client posted, in order. */
const posted: Record<string, unknown>[] = [];
/** When set, the next decision request waits until the test releases it. */
let hold: Promise<void> | null = null;

const server = setupServer(
  http.get('*/api/models', () => HttpResponse.json(MANIFEST)),
  http.get('*/api/nodes', () => HttpResponse.json(NODES)),
  http.get('*/api/test-rows', () => HttpResponse.json(ROWS)),
  http.post('*/api/decisions/all', async ({ request }) => {
    posted.push((await request.json()) as Record<string, unknown>);
    if (hold !== null) await hold;
    return HttpResponse.json({
      decisions: [{ decision: 'VRU', probability: 0.61, threshold: 0.2, model: 'vru-logistic_regression-smote' }],
    });
  }),
);

beforeAll(() => server.listen({ onUnhandledRequest: 'error' }));
afterEach(() => {
  server.resetHandlers();
  posted.length = 0;
  hold = null;
  cleanup();
});
afterAll(() => server.close());

const renderApp = () =>
  render(() => (
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <App />
    </QueryClientProvider>
  ));

test('clicking a held-out row posts that row and shows its label beside the answer', async () => {
  renderApp();

  const models = screen.getByRole('region', { name: 'Models' });
  expect(await within(models).findByText('vru-logistic_regression-smote')).toBeInTheDocument();
  expect(within(models).getByText('0.500 [0.400, 0.600]')).toBeInTheDocument();
  (await screen.findByText('#340')).click();

  await waitFor(() => expect(posted).toHaveLength(1));
  expect(posted[0]).toEqual({
    OCC_HOUR: 20,
    OCC_DOW: 'Tuesday',
    OCC_MONTH: 'May',
    LAT_WGS84: 43.6660597051634,
    LONG_WGS84: -79.3850327474512,
  });
  expect(await screen.findByText('Held-out row #340')).toBeInTheDocument();
  expect(await screen.findByText('✔ matches')).toBeInTheDocument();
  expect(await screen.findByText('0.610')).toBeInTheDocument();
  expect(screen.getByText('yes')).toBeInTheDocument();
  expect(screen.getByText(/"OCC_HOUR":20/)).toBeInTheDocument();
  expect(within(models).getByText('vru-logistic_regression-smote').closest('tr')).toHaveClass('bg-green-50');
});

test('picking a second row posts the second row rather than the first', async () => {
  renderApp();

  (await screen.findByText('#340')).click();
  (await screen.findByText('#341')).click();

  await waitFor(() => expect(posted.at(-1)).toMatchObject({ OCC_HOUR: 11, OCC_DOW: 'Saturday', OCC_MONTH: 'October' }));
  expect(await screen.findByText('Held-out row #341')).toBeInTheDocument();
  expect(await screen.findByText('✗ misses')).toBeInTheDocument();
  const models = screen.getByRole('region', { name: 'Models' });
  expect(within(models).getByText('vru-logistic_regression-smote').closest('tr')).toHaveClass('bg-red-50');
});

test('editing the hour after a pick drops the row and its expected answer', async () => {
  renderApp();

  (await screen.findByText('#340')).click();
  await screen.findByText('Held-out row #340');

  const slider = screen.getByRole('slider', { name: /Hour/ });
  slider.dispatchEvent(new Event('input', { bubbles: true }));

  await waitFor(() => expect(screen.queryByText('Held-out row #340')).toBeNull());
  const models = screen.getByRole('region', { name: 'Models' });
  expect(within(models).getByText('vru-logistic_regression-smote').closest('tr')).not.toHaveClass('bg-green-50');
  expect(within(models).getByText('vru-logistic_regression-smote').closest('tr')).not.toHaveClass('bg-red-50');
});

test('the predicting spinner sits in the inputs card while a request is in flight', async () => {
  let release!: () => void;
  hold = new Promise<void>((resolve) => {
    release = resolve;
  });
  renderApp();

  (await screen.findByText('#340')).click();
  await waitFor(() => expect(posted).toHaveLength(1));

  const inputs = screen.getByRole('region', { name: 'Inputs' });
  const models = screen.getByRole('region', { name: 'Models' });
  expect(within(inputs).getByText('Predicting…')).toBeInTheDocument();
  expect(within(models).queryByText('Predicting…')).toBeNull();

  release();
  expect(await screen.findByText('0.610')).toBeInTheDocument();
  await waitFor(() => expect(within(inputs).queryByText('Predicting…')).toBeNull());
});

test('a map-data error is reported in the inputs card', async () => {
  server.use(
    http.get('*/api/nodes', () =>
      HttpResponse.json(
        { detail: [{ loc: ['nodes'], msg: 'unavailable', type: 'service_unavailable' }] },
        { status: 503 },
      ),
    ),
  );
  renderApp();

  const inputs = screen.getByRole('region', { name: 'Inputs' });
  expect(await within(inputs).findByText('nodes: unavailable')).toBeInTheDocument();
});
