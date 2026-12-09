import type { LatLngBoundsExpression, LeafletPointerEvent } from 'leaflet';
import { DivIcon, LeafletMap, Marker, Rectangle, TileLayer } from 'leaflet';
import { createEffect, onSettled } from 'solid-js';
import 'leaflet/styles.css';
import { type LatLng, TRAINING_BOUNDS } from '../lib/features';
import { pickFromClick } from '../lib/snap';

interface MapPickerProps {
  /** Snap nodes from `GET /nodes`; without them pickFromClick falls back to the raw click. */
  nodes: LatLng[];
  selected: LatLng | null;
  onPick: (node: LatLng) => void;
}

/** The trained coordinate area, from the bounds the API validates against. */
const TRAINING_AREA: LatLngBoundsExpression = [
  [TRAINING_BOUNDS.south, TRAINING_BOUNDS.west],
  [TRAINING_BOUNDS.north, TRAINING_BOUNDS.east],
];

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

  onSettled(() => {
    if (!el) return;
    map = new LeafletMap(el);
    map.fitBounds(TRAINING_AREA, { padding: [FIT_PADDING_PX, FIT_PADDING_PX] });
    new TileLayer(TILE_URL, { maxZoom: 19, attribution: TILE_ATTRIBUTION }).addTo(map);
    // Casing first, then the line: the white under-edge keeps the box legible on
    // busy tiles, the same way road labels get a halo.
    new Rectangle(TRAINING_AREA, BOX_CASING_STYLE).addTo(map);
    new Rectangle(TRAINING_AREA, BOX_STYLE).addTo(map);
    map.on('click', (e: LeafletPointerEvent) => {
      const clicked: LatLng = { lat: e.latlng.lat, lng: e.latlng.lng };
      props.onPick(pickFromClick(props.nodes, clicked));
    });
    // Setup and teardown in one place: the cheatsheet's component-level shape.
    return () => map?.remove();
  });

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
