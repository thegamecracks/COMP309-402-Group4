export type ThemeMode = 'light' | 'system' | 'dark';

/** Whether the page should render dark: an explicit choice wins, otherwise the OS preference. */
export const resolveDark = (mode: ThemeMode, prefersDark: boolean): boolean =>
  mode === 'dark' || (mode === 'system' && prefersDark);

/** Saved mode if valid, system as the default. Takes a getter so tests need no storage. */
export const loadMode = (get: () => string | null): ThemeMode => {
  const saved = get();
  return saved === 'light' || saved === 'dark' || saved === 'system' ? saved : 'system';
};
