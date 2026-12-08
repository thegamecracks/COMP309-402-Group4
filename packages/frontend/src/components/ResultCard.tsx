import { Show } from 'solid-js';
import { asDone, type PredictState } from '../lib/predict-state';

const ResultCard = (props: { state: PredictState }) => (
  <Show when={asDone(props.state)} keyed>
    {(state) => (
      <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
        <div class="text-sm font-semibold">{state.result.prediction}</div>
        <div class="text-sm text-neutral-600">{(state.result.probability * 100).toFixed(1)}% confidence</div>
      </div>
    )}
  </Show>
);

export default ResultCard;
