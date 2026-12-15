import { Show } from 'solid-js';
import type { DecisionResult } from '../api/model';

/** The top-ranked candidate's verdict, projected from the batch rather than fetched again. */
const ResultCard = (props: { row: DecisionResult | null }) => (
  <Show when={props.row}>
    {(row) => (
      <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
        <div class="text-sm font-semibold">{row().decision}</div>
        <div class="text-sm tabular-nums text-neutral-600">
          {row().probability.toFixed(3)} at cutoff {row().threshold.toFixed(3)}
        </div>
      </div>
    )}
  </Show>
);

export default ResultCard;
