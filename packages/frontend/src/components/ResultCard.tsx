import { Show } from 'solid-js';
import { asDone, type PredictState } from '../lib/predict-state';

const ResultCard = (props: { state: PredictState }) => (
  <Show when={asDone(props.state)} keyed>
    {(state) => (
      <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
        {/* The scaffold returns one float; docs/build/api.md's pending response adds the decision label. */}
        <div class="text-sm font-semibold">Model value</div>
        <div class="text-sm tabular-nums text-neutral-600">{state.result.value.toFixed(3)}</div>
      </div>
    )}
  </Show>
);

export default ResultCard;
