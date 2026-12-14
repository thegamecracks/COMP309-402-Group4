import { expect, test } from '@rstest/core';
import { normalizeNodes } from '../src/lib/api';

test('reads the documented nodes envelope', () => {
  expect(normalizeNodes({ nodes: [{ lat: 43.586487, lng: -79.540454 }] })).toEqual([
    { lat: 43.586487, lng: -79.540454 },
  ]);
  expect(normalizeNodes([{ lat: 43.5, lng: -79.5 }])).toEqual([{ lat: 43.5, lng: -79.5 }]);
});

test('skips unreadable entries rather than trusting them', () => {
  expect(normalizeNodes({ nodes: [{ lat: 43.5 }, null, 'node', { lat: 43.5, lng: '79.5' }] })).toEqual([]);
});

test('treats a body that is not a node list as no nodes', () => {
  expect(normalizeNodes(null)).toEqual([]);
  expect(normalizeNodes({ nodes: 'nope' })).toEqual([]);
});
