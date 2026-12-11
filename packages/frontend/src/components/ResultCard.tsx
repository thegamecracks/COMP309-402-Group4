import { Show } from 'solid-js';
import { asDone, type PredictState } from '../lib/predict-state';

const ResultCard = (props: { state: PredictState }) => (
  <Show when={asDone(props.state)} keyed>
    {(state) => (
      <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
        <div class="text-sm font-semibold">{state.result.decision}</div>
        <div class="text-sm tabular-nums text-neutral-600">
          {state.result.probability.toFixed(3)} at cutoff {state.result.threshold.toFixed(3)}
        </div>
      </div>
    )}
  </Show>
);

export default ResultCard;
