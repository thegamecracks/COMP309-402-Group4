import { expect, test } from '@rstest/core';
import type { MapBounds } from '../src/api/model';
import { nearestNode, snapNode, suppliedPoint } from '../src/lib/snap';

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

test('snapNode ignores out-of-bounds points and missing nodes', () => {
  expect(snapNode(NODES, BOUNDS, { lat: 43.9, lng: -79.4 })).toBeNull();
  expect(snapNode([], BOUNDS, { lat: 43.66, lng: -79.39 })).toBeNull();
});

test('snapNode returns the nearest node inside bounds when enabled', () => {
  expect(snapNode(NODES, BOUNDS, { lat: 43.66, lng: -79.39 })).toEqual(NODES[0]);
  expect(snapNode(NODES, BOUNDS, { lat: 43.66, lng: -79.39 }, false)).toBeNull();
});

test('suppliedPoint keeps out-of-bounds and unsnapped points raw', () => {
  const click = { lat: 43.9, lng: -79.4 };
  expect(suppliedPoint(NODES, BOUNDS, click)).toEqual(click);
  expect(suppliedPoint(NODES, BOUNDS, click, false)).toEqual(click);
  expect(suppliedPoint([], BOUNDS, { lat: 0, lng: 0 })).toEqual({ lat: 0, lng: 0 });
});

test('suppliedPoint snaps in-bounds clicks to the nearest node', () => {
  expect(suppliedPoint(NODES, BOUNDS, { lat: 43.66, lng: -79.39 })).toEqual(NODES[0]);
});

test('suppliedPoint falls back to the raw click when snapping is off', () => {
  const click = { lat: 43.66, lng: -79.39 };
  expect(suppliedPoint(NODES, BOUNDS, click, false)).toEqual(click);
});
