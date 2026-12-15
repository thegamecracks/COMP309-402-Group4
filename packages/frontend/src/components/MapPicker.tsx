import type { LatLngBoundsExpression, LeafletPointerEvent } from 'leaflet';
import { DivIcon, LeafletMap, Marker, Rectangle, TileLayer } from 'leaflet';
import { createEffect, createSignal, onSettled } from 'solid-js';
import 'leaflet/styles.css';
import type { MapBounds } from '../api/model';
import type { LatLng } from '../lib/features';
import { pickFromClick } from '../lib/snap';

interface MapPickerProps {
  /** Snap nodes from `GET /api/nodes`; without them pickFromClick falls back to the raw click. */
  nodes: LatLng[];
  /** The trained box from `GET /api/nodes`; the map draws nothing and accepts no click until it lands. */
  bounds: MapBounds | null;
  selected: LatLng | null;
  onPick: (node: LatLng) => void;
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
  // Tracked as a signal rather than read from the `let`, so the box effect re-runs when the
  // map appears: a warm query cache hands over bounds before `onSettled` has built the map.
  const [ready, setReady] = createSignal(false);

  onSettled(() => {
    if (!el) return;
    map = new LeafletMap(el);
    map.setView(PENDING_VIEW.center, PENDING_VIEW.zoom);
    new TileLayer(TILE_URL, { maxZoom: 19, attribution: TILE_ATTRIBUTION }).addTo(map);
    map.on('click', (e: LeafletPointerEvent) => {
      // Fail closed: a point cannot be judged in scope before the box is known.
      if (!props.bounds) return;
      const clicked: LatLng = { lat: e.latlng.lat, lng: e.latlng.lng };
      props.onPick(pickFromClick(props.nodes, props.bounds, clicked));
    });
    setReady(true);
    // Setup and teardown in one place: the cheatsheet's component-level shape.
    return () => map?.remove();
  });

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
      map.fitBounds(area, { padding: [FIT_PADDING_PX, FIT_PADDING_PX] });
      box = [new Rectangle(area, BOX_CASING_STYLE).addTo(map), new Rectangle(area, BOX_STYLE).addTo(map)];
    },
  );

  createEffect(
    () => props.selected,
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
