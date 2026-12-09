import { createMemo, createSignal } from 'solid-js';
import { loadMode, resolveDark, STORAGE_KEY, type ThemeMode } from './theme';

// Shared theme state, so the header picker and the map's tile layer read the
// same truth. The key and the pre-paint rule live in theme.ts, which
// rsbuild.config.ts inlines, so the first paint and the store cannot drift.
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
