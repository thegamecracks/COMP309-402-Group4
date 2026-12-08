import type { LeafletPointerEvent } from 'leaflet';
import { DivIcon, LeafletMap, Marker, TileLayer } from 'leaflet';
import { createEffect, onCleanup, onSettled } from 'solid-js';
import 'leaflet/styles.css';
import type { LatLng } from '../lib/features';
import { nearestNode } from '../lib/snap';

interface MapPickerProps {
  /** Snap nodes from `GET /nodes`; empty falls back to posting the raw click point. */
  nodes: LatLng[];
  selected: LatLng | null;
  onPick: (node: LatLng) => void;
}

const TORONTO: [number, number] = [43.72, -79.38];

const pin = () =>
  new DivIcon({
    className: 'map-pin',
    html: '<div class="map-pin-dot"></div>',
    iconSize: [16, 16],
    iconAnchor: [8, 8],
  });

const MapPicker = (props: MapPickerProps) => {
  let el: HTMLDivElement | undefined;
  let map: LeafletMap | undefined;
  let marker: Marker | undefined;

  onSettled(() => {
    if (!el) return;
    map = new LeafletMap(el).setView(TORONTO, 11);
    new TileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
    map.on('click', (e: LeafletPointerEvent) => {
      const clicked: LatLng = { lat: e.latlng.lat, lng: e.latlng.lng };
      const picked = props.nodes.length > 0 ? nearestNode(props.nodes, clicked) : clicked;
      if (picked) props.onPick(picked);
    });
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

  onCleanup(() => map?.remove());

  return <div ref={(node) => (el = node)} class="h-full w-full" />;
};

export default MapPicker;
