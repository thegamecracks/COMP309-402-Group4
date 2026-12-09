import { expect, rstest, test } from '@rstest/core';
import { loadMode, resolveDark, STORAGE_KEY, themeBootstrapScript } from '../src/lib/theme';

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

/** Run the generated head script against a stored mode and a stubbed OS preference. */
const runBootstrap = (stored: string | null, prefersDark: boolean): boolean => {
  rstest.stubGlobal('matchMedia', (query: string) => ({ matches: prefersDark, media: query }));
  if (stored === null) localStorage.removeItem(STORAGE_KEY);
  else localStorage.setItem(STORAGE_KEY, stored);
  document.documentElement.classList.remove('dark');
  new Function(themeBootstrapScript())();
  return document.documentElement.classList.contains('dark');
};

test('the pre-paint script resolves every stored mode like the app does', () => {
  for (const stored of ['light', 'dark', 'system', 'bogus', null]) {
    for (const prefersDark of [true, false]) {
      expect(runBootstrap(stored, prefersDark)).toBe(
        resolveDark(
          loadMode(() => stored),
          prefersDark,
        ),
      );
    }
  }
});
