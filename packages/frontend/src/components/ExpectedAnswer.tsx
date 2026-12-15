import { createMemo, Show } from 'solid-js';
import type { SampleRow } from '../api/model';
import { matchesLabel, rowLabel } from '../lib/rows';
import LabelPill from './LabelPill';

interface ExpectedAnswerProps {
  /** The held-out row the inputs currently hold, so its labels are the expected answer. */
  row: SampleRow;
  /** The label the top-ranked candidate predicts, or null before the registry lands. */
  label: string | null;
  /** That candidate's decision for the row, or null while its batch is in flight. */
  decision: string | null;
}

/**
 * What the row's own labels say, beside what the top-ranked candidate answered.
 *
 * Both labels travel because the row has both: a candidate for VRU and a candidate for
 * BICYCLE disagree about which of them is the answer, so the one being answered for is
 * ringed rather than left to the reader to infer.
 */
const ExpectedAnswer = (props: ExpectedAnswerProps) => {
  const truth = createMemo(() => rowLabel(props.row, props.label));
  const matches = createMemo(() => matchesLabel(props.row, props.label, props.decision));

  return (
    <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
      <div class="flex items-center justify-between gap-2">
        <span class="text-sm font-semibold">Held-out row #{props.row.index}</span>
        {/* A miss is a value, not an absence: `when` takes the null test, not the boolean. */}
        <Show when={matches() !== null}>
          <span
            class={[
              'text-xs font-medium',
              matches() ? 'text-green-700 dark:text-green-400' : 'text-red-700 dark:text-red-400',
            ]}
          >
            {matches() ? '✔ matches' : '✗ misses'}
          </span>
        </Show>
      </div>
      <div class="mt-1 flex gap-1">
        <LabelPill name="VRU" on={props.row.VRU} active={props.label === 'VRU'} />
        <LabelPill name="BICYCLE" on={props.row.BICYCLE} active={props.label === 'BICYCLE'} />
      </div>
      <dl class="mt-1 flex flex-col text-xs text-neutral-600 dark:text-neutral-300">
        <div class="flex justify-between gap-2">
          <dt>Expected {props.label ?? 'label'}</dt>
          <dd class="tabular-nums">{truth() === null ? '—' : truth() ? 'yes' : 'no'}</dd>
        </div>
        <div class="flex justify-between gap-2">
          <dt>Predicted</dt>
          <dd class="tabular-nums">{props.decision ?? '—'}</dd>
        </div>
      </dl>
    </div>
  );
};

export default ExpectedAnswer;
