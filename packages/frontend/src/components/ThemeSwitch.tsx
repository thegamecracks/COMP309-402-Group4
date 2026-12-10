import type { Component } from 'solid-js';
import { createEffect, For } from 'solid-js';
import { isDark, setThemeMode, themeMode } from '../lib/theme-store';
import { MoonIcon, SunIcon, SystemIcon } from './icons';

const OPTIONS: { mode: 'light' | 'system' | 'dark'; label: string; Icon: Component }[] = [
  { mode: 'light', label: 'Light', Icon: SunIcon },
  { mode: 'system', label: 'System', Icon: SystemIcon },
  { mode: 'dark', label: 'Dark', Icon: MoonIcon },
];

const buttonClass =
  'rounded px-1 py-0.5 text-neutral-400 hover:text-neutral-900 dark:hover:text-neutral-100 aria-pressed:bg-neutral-900 aria-pressed:text-white dark:aria-pressed:bg-neutral-100 dark:aria-pressed:text-neutral-900';

/** Light / system / dark picker; system follows the OS and is the default. */
const ThemeSwitch = () => {
  // The head script set <html>'s class pre-paint; this keeps it live.
  createEffect(
    () => isDark(),
    (dark) => {
      document.documentElement.classList.toggle('dark', dark);
    },
  );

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
            aria-pressed={themeMode() === option ? 'true' : 'false'}
            onClick={() => setThemeMode(option)}
          >
            <Icon />
          </button>
        )}
      </For>
    </fieldset>
  );
};

export default ThemeSwitch;
