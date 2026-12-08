import { type Component, createEffect, createSignal, For, onCleanup } from 'solid-js';
import { loadMode, resolveDark, type ThemeMode } from '../lib/theme';
import { MoonIcon, SunIcon, SystemIcon } from './icons';

const STORAGE_KEY = 'comp309-theme';

const OPTIONS: { mode: ThemeMode; label: string; Icon: Component }[] = [
  { mode: 'light', label: 'Light', Icon: SunIcon },
  { mode: 'system', label: 'System', Icon: SystemIcon },
  { mode: 'dark', label: 'Dark', Icon: MoonIcon },
];

const buttonClass =
  'rounded px-1 py-0.5 text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 aria-pressed:bg-neutral-900 aria-pressed:text-white dark:aria-pressed:bg-neutral-100 dark:aria-pressed:text-neutral-900';

/** Light / system / dark picker; system follows the OS and is the default. */
const ThemeSwitch = () => {
  const [mode, setMode] = createSignal<ThemeMode>(
    loadMode(() => {
      try {
        return localStorage.getItem(STORAGE_KEY);
      } catch {
        return null;
      }
    }),
  );

  const prefers = window.matchMedia('(prefers-color-scheme: dark)');
  const apply = (value: ThemeMode) =>
    document.documentElement.classList.toggle('dark', resolveDark(value, prefers.matches));
  const onPreferenceChange = () => {
    if (mode() === 'system') apply('system');
  };
  prefers.addEventListener('change', onPreferenceChange);
  onCleanup(() => prefers.removeEventListener('change', onPreferenceChange));

  createEffect(
    () => mode(),
    (value) => {
      apply(value);
    },
  );

  const pick = (value: ThemeMode) => {
    setMode(value);
    try {
      localStorage.setItem(STORAGE_KEY, value);
    } catch {
      // Private browsing may refuse storage; the choice still applies for this visit.
    }
  };

  return (
    <fieldset
      class="m-0 flex items-center gap-0.5 rounded-md border border-neutral-200 p-0.5 dark:border-neutral-800"
      aria-label="Theme"
    >
      <For each={OPTIONS}>
        {({ mode: option, label, Icon }) => (
          <button
            type="button"
            class={buttonClass}
            title={label}
            aria-pressed={mode() === option ? 'true' : 'false'}
            onClick={() => pick(option)}
          >
            <Icon />
          </button>
        )}
      </For>
    </fieldset>
  );
};

export default ThemeSwitch;
