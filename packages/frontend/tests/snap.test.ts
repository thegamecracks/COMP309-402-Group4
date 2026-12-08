import { expect, test } from '@rstest/core';
import { nearestNode } from '../src/lib/snap';

const NODES = [
  { lat: 43.65, lng: -79.38 },
  { lat: 43.7, lng: -79.4 },
];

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
