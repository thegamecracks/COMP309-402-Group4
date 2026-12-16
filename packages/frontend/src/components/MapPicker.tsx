import type { LatLngBoundsExpression, LeafletPointerEvent } from 'leaflet';
import { Canvas, CircleMarker, DivIcon, LeafletMap, Marker, Polyline, Rectangle, TileLayer } from 'leaflet';
import { createEffect, createSignal, onSettled } from 'solid-js';
import 'leaflet/styles.css';
import type { MapBounds } from '../api/model';
import type { LatLng } from '../lib/features';
import { snapNode } from '../lib/snap';

interface MapPickerProps {
  /** Snap nodes from `GET /api/nodes`; the raw click is passed up and snapped by the app. */
  nodes: LatLng[];
  /** The trained box from `GET /api/nodes`; the map draws nothing and accepts no click until it lands. */
  bounds: MapBounds | null;
  /** The raw click, pinned as-is so flipping snapping never moves it. */
  selected: LatLng | null;
  /** The nearest node currently supplied to the API, or null when the click is not snapped. */
  snapNode: LatLng | null;
  /** Whether the snap toggle is on; hover previews only while it is. */
  snapping: boolean;
  onPick: (point: LatLng) => void;
}

/**
 * Where the camera sits before the box arrives: a downtown view, so the tiles are the
 * city rather than the whole world for the one request the box takes. It is a camera
 * position and nothing else — the box is drawn from the response, never from this, and
 * a click is refused until the response has been read.
 */
const PENDING_VIEW = { center: [43.7, -79.4] as [number, number], zoom: 11 };

/** Screen margin kept around the training area when the map first fits it. */
const FIT_PADDING_PX = 24;

/** The accent blue shared with the pin, so box and marker read as one system. */
const BOX_BLUE = '#2563eb';

/** White casing drawn under the box line, so it reads against any tile beneath it. */
const BOX_CASING_STYLE = {
  color: '#ffffff',
  weight: 4,
  opacity: 0.9,
  fill: false,
  interactive: false,
} as const;

/** The box line: solid accent blue with a faint fill so the region reads as a region. */
const BOX_STYLE = {
  color: BOX_BLUE,
  weight: 2,
  fillOpacity: 0.06,
  interactive: false,
} as const;

/** The training intersections: small grey dots under every other map mark. */
const NODE_STYLE = {
  radius: 2,
  stroke: false,
  fill: true,
  fillColor: '#6b7280',
  fillOpacity: 0.55,
  interactive: false,
} as const;

/** Canvas keeps 14k dots cheap; test DOMs without a 2D context fall back to SVG. */
const supportsCanvas = (): boolean => {
  const probe = document.createElement('canvas');
  return typeof probe.getContext === 'function' && probe.getContext('2d') !== null;
};

/** The supplied snap node: a blue ring with a white centre, distinct from the raw pin. */
const SNAP_STYLE = {
  radius: 7,
  color: BOX_BLUE,
  weight: 2,
  fill: true,
  fillColor: '#ffffff',
  fillOpacity: 1,
  interactive: false,
} as const;

/** The hover preview: a dashed blue line with a white casing, and a lighter hollow ring. */
const PREVIEW_LINE_CASING_STYLE = {
  color: '#ffffff',
  weight: 4,
  opacity: 0.85,
  fill: false,
  interactive: false,
} as const;

const PREVIEW_LINE_STYLE = {
  color: BOX_BLUE,
  weight: 2,
  opacity: 0.85,
  dashArray: '6 6',
  fill: false,
  interactive: false,
} as const;

const PREVIEW_RING_STYLE = {
  radius: 6,
  color: BOX_BLUE,
  weight: 1.5,
  opacity: 0.55,
  fill: false,
  interactive: false,
} as const;

/** Under this many screen pixels the line collapses to a sliver, so hide it. */
const PREVIEW_MIN_LINE_PX = 2;

/** The pin: a 16px dot with its anchor at the centre, so it sits on the node exactly. */
const PIN_PX = 16;

const pin = () =>
  new DivIcon({
    className: 'map-pin',
    html: '<div class="map-pin-dot"></div>',
    iconSize: [PIN_PX, PIN_PX],
    iconAnchor: [PIN_PX / 2, PIN_PX / 2],
  });

/** Standard OSM raster. Dark mode darkens it with a CSS filter (see App.css):
 * keyless and licence-clean, so the attribution below never changes. */
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const TILE_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

const MapPicker = (props: MapPickerProps) => {
  let el: HTMLDivElement | undefined;
  let map: LeafletMap | undefined;
  let marker: Marker | undefined;
  let box: Rectangle[] | undefined;
  let nodeLayers: CircleMarker[] = [];
  let nodeRenderer: Canvas | undefined;
  let snapMarker: CircleMarker | undefined;
  let previewCasing: Polyline | undefined;
  let previewLine: Polyline | undefined;
  let previewRing: CircleMarker | undefined;
  // Tracked as a signal rather than read from the `let`, so the box effect re-runs when the
  // map appears: a warm query cache hands over bounds before `onSettled` has built the map.
  const [ready, setReady] = createSignal(false);

  const clearPreviewLine = () => {
    previewCasing?.remove();
    previewCasing = undefined;
    previewLine?.remove();
    previewLine = undefined;
  };

  const clearPreview = () => {
    clearPreviewLine();
    previewRing?.remove();
    previewRing = undefined;
  };

  const showPreview = (cursor: LatLng) => {
    if (!map) return;
    const box = props.bounds;
    if (!props.snapping || box === null) {
      clearPreview();
      return;
    }
    const node = snapNode(props.nodes, box, cursor, true);
    if (node === null) {
      clearPreview();
      return;
    }
    if (!previewRing) {
      previewRing = new CircleMarker([node.lat, node.lng], PREVIEW_RING_STYLE).addTo(map);
    } else {
      previewRing.setLatLng([node.lat, node.lng]);
    }
    const cursorPx = map.latLngToContainerPoint([cursor.lat, cursor.lng]);
    const nodePx = map.latLngToContainerPoint([node.lat, node.lng]);
    const distance = Math.hypot(cursorPx.x - nodePx.x, cursorPx.y - nodePx.y);
    if (distance < PREVIEW_MIN_LINE_PX) {
      clearPreviewLine();
      return;
    }
    const latlngs: [number, number][] = [
      [cursor.lat, cursor.lng],
      [node.lat, node.lng],
    ];
    if (!previewCasing || !previewLine) {
      clearPreviewLine();
      previewCasing = new Polyline(latlngs, PREVIEW_LINE_CASING_STYLE).addTo(map);
      previewLine = new Polyline(latlngs, PREVIEW_LINE_STYLE).addTo(map);
    } else {
      previewCasing.setLatLngs(latlngs);
      previewLine.setLatLngs(latlngs);
    }
  };

  onSettled(() => {
    if (!el) return;
    map = new LeafletMap(el);
    map.setView(PENDING_VIEW.center, PENDING_VIEW.zoom);
    new TileLayer(TILE_URL, { maxZoom: 19, attribution: TILE_ATTRIBUTION }).addTo(map);
    map.on('click', (e: LeafletPointerEvent) => {
      // Fail closed: a point cannot be judged in scope before the box is known.
      if (!props.bounds) return;
      const clicked: LatLng = { lat: e.latlng.lat, lng: e.latlng.lng };
      props.onPick(clicked);
    });
    map.on('pointermove', (e: LeafletPointerEvent) => {
      showPreview({ lat: e.latlng.lat, lng: e.latlng.lng });
    });
    map.on('pointerout', () => clearPreview());
    setReady(true);
    // Setup and teardown in one place: the cheatsheet's component-level shape.
    return () => map?.remove();
  });

  // Every training node stays visible regardless of the snap toggle, so flipping the
  // toggle never redraws the map.
  createEffect(
    () => {
      if (!ready()) return null;
      return props.nodes.map((node) => ({ lat: node.lat, lng: node.lng }));
    },
    (nodes) => {
      if (!map) return;
      for (const layer of nodeLayers) layer.remove();
      nodeLayers = [];
      if (nodes === null || nodes.length === 0) return;
      if (nodeRenderer === undefined && supportsCanvas()) {
        nodeRenderer = new Canvas({ padding: 0.5 });
      }
      const options = nodeRenderer ? { ...NODE_STYLE, renderer: nodeRenderer } : NODE_STYLE;
      for (const node of nodes) {
        const layer = new CircleMarker([node.lat, node.lng], options);
        layer.addTo(map);
        nodeLayers.push(layer);
      }
    },
  );

  // The box arrives with the node list, so it is drawn here rather than at setup:
  // casing first, then the line, the white under-edge keeping it legible on busy tiles
  // the same way road labels get a halo.
  createEffect(
    () => {
      if (!ready()) return null;
      const bounds = props.bounds;
      if (!bounds) return null;
      // Read the four edges in the tracking scope and hand the effect a plain box.
      return { south: bounds.south, north: bounds.north, west: bounds.west, east: bounds.east };
    },
    (bounds) => {
      if (!map) return;
      for (const shape of box ?? []) shape.remove();
      box = undefined;
      if (!bounds) return;
      const area: LatLngBoundsExpression = [
        [bounds.south, bounds.west],
        [bounds.north, bounds.east],
      ];
      map.fitBounds(area, { padding: [FIT_PADDING_PX, FIT_PADDING_PX], animate: false });
      box = [new Rectangle(area, BOX_CASING_STYLE).addTo(map), new Rectangle(area, BOX_STYLE).addTo(map)];
    },
  );

  createEffect(
    () => {
      if (!ready() || !props.snapping || props.bounds === null) return false;
      return props.nodes.length > 0;
    },
    (active) => {
      if (!active) clearPreview();
    },
  );

  createEffect(
    () => {
      if (!ready()) return null;
      const point = props.snapNode;
      return point ? { lat: point.lat, lng: point.lng } : null;
    },
    (point) => {
      if (!map) return;
      if (!point) {
        snapMarker?.remove();
        snapMarker = undefined;
        return;
      }
      if (!snapMarker) {
        snapMarker = new CircleMarker([point.lat, point.lng], SNAP_STYLE).addTo(map);
      } else {
        snapMarker.setLatLng([point.lat, point.lng]);
      }
    },
  );

  createEffect(
    () => {
      if (!ready()) return null;
      const point = props.selected;
      return point ? { lat: point.lat, lng: point.lng } : null;
    },
    (point) => {
      if (!map) return;
      if (!point) {
        marker?.remove();
        marker = undefined;
        return;
      }
      if (!marker) {
        marker = new Marker([point.lat, point.lng], { icon: pin() }).addTo(map);
      } else {
        marker.setLatLng([point.lat, point.lng]);
      }
      map.panTo([point.lat, point.lng]);
    },
  );

  return <div ref={(node) => (el = node)} class="h-full w-full" />;
};

export default MapPicker;
