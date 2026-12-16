import { afterAll, afterEach, beforeAll, expect, test } from '@rstest/core';
import { cleanup, render, screen, waitFor, within } from '@solidjs/testing-library';
import { QueryClient, QueryClientProvider } from '@tanstack/solid-query';
import { HttpResponse, http } from 'msw';
import { setupServer } from 'msw/node';
import App from '../src/App';

/**
 * The snap toggle end to end through the app: a map click keeps its raw pin but posts
 * the nearest node while snapping is on, and flipping the toggle switches the posted
 * point without moving the click.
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

/** The box's centre is 43.675, -79.4; the first node is deliberately not at the centre. */
const NODES = {
  nodes: [
    { lat: 43.68, lng: -79.4 },
    { lat: 43.7, lng: -79.38 },
  ],
  bounds: { south: 43.6, north: 43.75, west: -79.45, east: -79.35 },
};

const ROWS = {
  test: MANIFEST.test,
  seed: 42,
  sampled: 1,
  rows: [
    {
      index: 340,
      OCC_HOUR: 20,
      OCC_DOW: 'Tuesday',
      OCC_MONTH: 'May',
      LAT_WGS84: 43.675,
      LONG_WGS84: -79.4,
      VRU: true,
      BICYCLE: true,
    },
  ],
};

/** Every row the client posted, in order. */
const posted: Record<string, unknown>[] = [];

const server = setupServer(
  http.get('*/api/models', () => HttpResponse.json(MANIFEST)),
  http.get('*/api/nodes', () => HttpResponse.json(NODES)),
  http.get('*/api/test-rows', () => HttpResponse.json(ROWS)),
  http.post('*/api/decisions/all', async ({ request }) => {
    posted.push((await request.json()) as Record<string, unknown>);
    return HttpResponse.json({
      decisions: [{ decision: 'VRU', probability: 0.61, threshold: 0.2, model: 'vru-logistic_regression-smote' }],
    });
  }),
);

// Leaflet needs a sized container; happy-dom reports zero by default.
const originalWidth = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientWidth');
const originalHeight = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'clientHeight');

beforeAll(() => {
  server.listen({ onUnhandledRequest: 'error' });
  Object.defineProperty(HTMLElement.prototype, 'clientWidth', { configurable: true, get: () => 800 });
  Object.defineProperty(HTMLElement.prototype, 'clientHeight', { configurable: true, get: () => 600 });
});
afterEach(() => {
  server.resetHandlers();
  posted.length = 0;
  cleanup();
});
afterAll(() => {
  server.close();
  if (originalWidth) Object.defineProperty(HTMLElement.prototype, 'clientWidth', originalWidth);
  if (originalHeight) Object.defineProperty(HTMLElement.prototype, 'clientHeight', originalHeight);
});

const renderApp = () =>
  render(() => (
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <App />
    </QueryClientProvider>
  ));

const waitForMap = async () => {
  // Two node circles and the two box rectangles mean the nodes arrived and fitBounds ran.
  await waitFor(() => expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBeGreaterThanOrEqual(4));
};

const clickMap = () => {
  const map = document.querySelector('.leaflet-container');
  if (!(map instanceof HTMLElement)) throw new Error('map not rendered');
  map.dispatchEvent(new MouseEvent('click', { bubbles: true, clientX: 400, clientY: 300 }));
};

test('a map click posts the nearest node while keeping the raw coordinates in the line', async () => {
  renderApp();
  const toggle = await screen.findByRole('checkbox', { name: /Snap to nearest intersection/ });
  await waitFor(() => expect(toggle).toBeEnabled());
  expect(toggle).toBeChecked();
  await waitForMap();

  clickMap();

  await waitFor(() => expect(posted).toHaveLength(1));
  expect(posted[0]).toMatchObject({ LAT_WGS84: 43.68, LONG_WGS84: -79.4 });
  expect(
    await screen.findByText(/^Coordinates: \d+\.\d{5}, -\d+\.\d{5} \(nearest: 43\.68000, -79\.40000\)$/),
  ).toBeInTheDocument();
});

test('turning snapping off posts the preserved raw click and turning it back on restores the node', async () => {
  renderApp();
  const toggle = await screen.findByRole('checkbox', { name: /Snap to nearest intersection/ });
  await waitFor(() => expect(toggle).toBeEnabled());
  await waitForMap();

  clickMap();
  await waitFor(() => expect(posted).toHaveLength(1));
  expect(posted[0]).toMatchObject({ LAT_WGS84: 43.68, LONG_WGS84: -79.4 });

  toggle.click();
  await waitFor(() => expect(posted).toHaveLength(2));
  const raw = posted[1] as { LAT_WGS84: number; LONG_WGS84: number };
  expect(raw.LAT_WGS84).not.toBe(43.68);
  expect(raw.LAT_WGS84).toBeCloseTo(43.675, 2);
  expect(raw.LONG_WGS84).toBeCloseTo(-79.4, 2);
  const rawText = `Coordinates: ${raw.LAT_WGS84.toFixed(5)}, ${raw.LONG_WGS84.toFixed(5)}`;
  expect(await screen.findByText(rawText)).toBeInTheDocument();

  toggle.click();
  await waitFor(() => expect(screen.getByText(`${rawText} (nearest: 43.68000, -79.40000)`)).toBeInTheDocument());
  const preview = screen.getByText(/"LAT_WGS84":43.68/);
  expect(preview).toBeInTheDocument();
});

test('picking a test row keeps its raw coordinates even while snapping is on', async () => {
  renderApp();
  const toggle = await screen.findByRole('checkbox', { name: /Snap to nearest intersection/ });
  await waitFor(() => expect(toggle).toBeEnabled());
  await waitForMap();

  (await screen.findByText('#340')).click();

  await waitFor(() => expect(posted).toHaveLength(1));
  expect(posted[0]).toMatchObject({ LAT_WGS84: 43.675, LONG_WGS84: -79.4 });
  expect(await screen.findByText('Coordinates: 43.67500, -79.40000')).toBeInTheDocument();
  expect(screen.queryByText(/nearest:/)).toBeNull();
});

test('the toggle is disabled when the map data fails to load', async () => {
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
  const toggle = within(inputs).getByRole('checkbox', { name: /Snap to nearest intersection/ });
  expect(toggle).toBeDisabled();
  expect(toggle).not.toBeChecked();
});

test('hovering with snapping on shows a preview line and ring, and leaving hides them', async () => {
  renderApp();
  const toggle = await screen.findByRole('checkbox', { name: /Snap to nearest intersection/ });
  await waitFor(() => expect(toggle).toBeEnabled());
  await waitForMap();

  const map = document.querySelector('.leaflet-container');
  if (!(map instanceof HTMLElement)) throw new Error('map not rendered');
  const baseline = document.querySelectorAll('.leaflet-overlay-pane path').length;

  map.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 400, clientY: 300 }));
  await waitFor(() =>
    expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBeGreaterThanOrEqual(baseline + 3),
  );
  expect(document.querySelector('.leaflet-overlay-pane path[stroke-dasharray]')).not.toBeNull();

  map.dispatchEvent(new MouseEvent('pointerout', { bubbles: true, relatedTarget: document.body }));
  await waitFor(() => expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBe(baseline));
});

test('turning snapping off clears the hover preview and stops it reappearing', async () => {
  renderApp();
  const toggle = await screen.findByRole('checkbox', { name: /Snap to nearest intersection/ });
  await waitFor(() => expect(toggle).toBeEnabled());
  await waitForMap();

  const map = document.querySelector('.leaflet-container');
  if (!(map instanceof HTMLElement)) throw new Error('map not rendered');
  const baseline = document.querySelectorAll('.leaflet-overlay-pane path').length;

  map.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 400, clientY: 300 }));
  await waitFor(() =>
    expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBeGreaterThanOrEqual(baseline + 3),
  );

  toggle.click();
  await waitFor(() => expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBe(baseline));

  map.dispatchEvent(new MouseEvent('pointermove', { bubbles: true, clientX: 400, clientY: 300 }));
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(document.querySelectorAll('.leaflet-overlay-pane path').length).toBe(baseline);
});
