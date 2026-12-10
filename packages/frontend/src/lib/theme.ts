export type ThemeMode = 'light' | 'system' | 'dark';

/** Where the chosen mode is saved; the pre-paint script reads the same key. */
export const STORAGE_KEY = 'comp309-theme';

/** Whether the page should render dark: an explicit choice wins, otherwise the OS preference. */
export const resolveDark = (mode: ThemeMode, prefersDark: boolean): boolean =>
  mode === 'dark' || (mode === 'system' && prefersDark);

/** Saved mode if valid, system as the default. Takes a getter so tests need no storage. */
export const loadMode = (get: () => string | null): ThemeMode => {
  const saved = get();
  return saved === 'light' || saved === 'dark' || saved === 'system' ? saved : 'system';
};

/**
 * The pre-paint script `rsbuild.config.ts` inlines into the HTML head. It is
 * built from the same key and rule the app uses, so a change to either cannot
 * leave the first paint resolving a different theme than the store.
 */
export const themeBootstrapScript = (): string =>
  `try{var read=function(){try{return localStorage.getItem(${JSON.stringify(STORAGE_KEY)})}catch(e){return null}};` +
  `var dark=(${resolveDark})((${loadMode})(read),matchMedia('(prefers-color-scheme: dark)').matches);` +
  `document.documentElement.classList.toggle('dark',dark)}catch(e){}`;
