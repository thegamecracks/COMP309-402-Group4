import { expect, test } from '@rstest/core';
import { flush } from 'solid-js';
import { STORAGE_KEY } from '../src/lib/theme';
import { isDark, setThemeMode, themeMode } from '../src/lib/theme-store';

test('the store writes a choice back and resolves dark from it', () => {
  setThemeMode('dark');
  flush();

  expect(themeMode()).toBe('dark');
  expect(localStorage.getItem(STORAGE_KEY)).toBe('dark');
  expect(isDark()).toBe(true);
});
