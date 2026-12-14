import { expect, test } from '@rstest/core';
import type { MapBounds } from '../src/api/model';
import { nearestNode, pickFromClick } from '../src/lib/snap';

const NODES = [
  { lat: 43.65, lng: -79.38 },
  { lat: 43.7, lng: -79.4 },
];

/** A box the API could have served, independent of any real bundle's numbers. */
const BOUNDS: MapBounds = { south: 43.6, north: 43.75, west: -79.45, east: -79.35 };

test('picks the closest node', () => {
  expect(nearestNode(NODES, { lat: 43.66, lng: -79.39 })).toEqual(NODES[0]);
  expect(nearestNode(NODES, { lat: 43.695, lng: -79.41 })).toEqual(NODES[1]);
});

test('returns null for an empty node list', () => {
  expect(nearestNode([], { lat: 43.65, lng: -79.38 })).toBeNull();
});

test('keeps the first node on a tie', () => {
  const tied = [
    { lat: 43.65, lng: -79.38 },
    { lat: 43.65, lng: -79.36 },
  ];
  expect(nearestNode(tied, { lat: 43.65, lng: -79.37 })).toEqual(tied[0]);
});

test('keeps out-of-bounds clicks for the scope warning instead of snapping', () => {
  const click = { lat: 43.9, lng: -79.4 };
  expect(pickFromClick(NODES, BOUNDS, click)).toEqual(click);
  expect(pickFromClick([], BOUNDS, { lat: 0, lng: 0 })).toEqual({ lat: 0, lng: 0 });
});

test('snaps in-bounds clicks to the nearest node', () => {
  expect(pickFromClick(NODES, BOUNDS, { lat: 43.66, lng: -79.39 })).toEqual(NODES[0]);
});

test('falls back to the raw click inside bounds when no nodes exist', () => {
  const click = { lat: 43.66, lng: -79.39 };
  expect(pickFromClick([], BOUNDS, click)).toEqual(click);
});
