import { createMemo, createSignal } from 'solid-js';
import { loadMode, resolveDark, type ThemeMode } from './theme';

/**
 * Shared theme state, so the header picker and the map's tile layer read the
 * same truth. STORAGE_KEY must match the inline head script in
 * rsbuild.config.ts, which applies the saved theme before first paint.
 */
const STORAGE_KEY = 'comp309-theme';

const prefers = window.matchMedia('(prefers-color-scheme: dark)');
const [mode, setMode] = createSignal<ThemeMode>(
  loadMode(() => {
    try {
      return localStorage.getItem(STORAGE_KEY);
    } catch {
      return null;
    }
  }),
);
const [prefersDark, setPrefersDark] = createSignal(prefers.matches);
prefers.addEventListener('change', (e) => setPrefersDark(e.matches));

/** The picker state: an explicit choice, or system. */
export const themeMode = mode;

/** Set the mode and remember it; private browsing may refuse, the visit keeps it. */
export const setThemeMode = (value: ThemeMode) => {
  setMode(value);
  try {
    localStorage.setItem(STORAGE_KEY, value);
  } catch {
    // Storage refused; the choice still applies for this visit.
  }
};

/** Whether the page should render dark right now, reactive to system flips. */
export const isDark = createMemo(() => resolveDark(mode(), prefersDark()));
