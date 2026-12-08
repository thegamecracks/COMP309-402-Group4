import { Show } from 'solid-js';
import { asFailed, type PredictState } from '../lib/predict-state';

const ErrorLine = (props: { state: PredictState }) => (
  <Show when={asFailed(props.state)} keyed>
    {(state) => <p class="text-sm text-red-600 dark:text-red-400">{state.message}</p>}
  </Show>
);

export default ErrorLine;
