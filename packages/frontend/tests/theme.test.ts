import { expect, test } from '@rstest/core';
import { loadMode, resolveDark } from '../src/lib/theme';

test('explicit choices beat the OS preference', () => {
  expect(resolveDark('dark', false)).toBe(true);
  expect(resolveDark('light', true)).toBe(false);
});

test('system follows the OS preference', () => {
  expect(resolveDark('system', true)).toBe(true);
  expect(resolveDark('system', false)).toBe(false);
});

test('loadMode keeps valid saved values and defaults to system', () => {
  expect(loadMode(() => 'dark')).toBe('dark');
  expect(loadMode(() => 'light')).toBe('light');
  expect(loadMode(() => 'system')).toBe('system');
  expect(loadMode(() => 'bogus')).toBe('system');
  expect(loadMode(() => null)).toBe('system');
});
