import { Show } from 'solid-js';
import { inBounds, type LatLng } from '../lib/features';

interface ScopeWarningProps {
  point: LatLng | null;
}

/** Danger notice when the selected point sits outside the trained bounds. */
const ScopeWarning = (props: ScopeWarningProps) => (
  <Show when={props.point !== null && !inBounds(props.point)}>
    <p class="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-950 dark:text-red-400">
      This point is outside the scope of the model's prediction capabilities.
    </p>
  </Show>
);

export default ScopeWarning;
