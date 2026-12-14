import { For, Show } from 'solid-js';
import type { DecisionResult, ManifestModel, SampleRow } from '../api/model';
import { matchesLabel } from '../lib/rows';

const cell = 'border-b border-neutral-200 px-1 py-0.5 text-left align-top dark:border-neutral-800';

/** How the candidate set votes: one verdict, several, or none to report. */
const agreement = (decisions: DecisionResult[]): string | null => {
  const verdicts = new Set(decisions.map((row) => row.decision));
  if (verdicts.size === 1) return `All candidates agree: ${[...verdicts][0]}`;
  if (verdicts.size > 1) return 'Candidates disagree.';
  return null;
};

interface CompareTableProps {
  decisions: DecisionResult[];
  candidates: ManifestModel[];
  /**
   * The held-out row the batch answers, or null when the inputs have moved off it.
   *
   * The markers are the row's labels against each candidate's decision, so they are only
   * honest while the row is the one that was posted.
   */
  row: SampleRow | null;
}

/** One row per candidate, so the demo can read where the matrix agrees. */
const CompareTable = (props: CompareTableProps) => {
  const candidateOf = (id: string) => props.candidates.find((candidate) => candidate.id === id) ?? null;

  /** Whether this candidate's decision matches the row's own label, or null when unknowable. */
  const correct = (id: string, decision: string): boolean | null =>
    props.row === null ? null : matchesLabel(props.row, candidateOf(id)?.label ?? null, decision);

  return (
    <Show when={props.decisions.length > 0}>
      <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
        <div class="mb-1 text-sm font-semibold">All candidates</div>
        <table class="w-full border-collapse text-sm">
          <thead>
            <tr class="text-xs text-neutral-500 dark:text-neutral-400">
              <th class={cell}>Candidate</th>
              <th class={cell}>Decision</th>
              <th class={cell}>Probability</th>
              <th class={cell}>Cutoff</th>
              <Show when={props.row !== null}>
                <th class={cell}>Row</th>
              </Show>
            </tr>
          </thead>
          <tbody>
            <For each={props.decisions}>
              {(row) => {
                // A miss is a value rather than an absence, so `when` tests for null.
                const verdict = () => correct(row.model, row.decision);
                return (
                  <tr>
                    <td class={cell}>{candidateOf(row.model)?.label ?? row.model}</td>
                    <td class={cell}>{row.decision}</td>
                    <td class={`${cell} tabular-nums`}>{row.probability.toFixed(3)}</td>
                    <td class={`${cell} tabular-nums`}>{row.threshold.toFixed(3)}</td>
                    <Show when={verdict() !== null}>
                      <td class={`${cell} text-center`} title={verdict() ? 'matches the row' : 'misses the row'}>
                        {verdict() ? '✔' : '✗'}
                      </td>
                    </Show>
                  </tr>
                );
              }}
            </For>
          </tbody>
        </table>
        <Show when={agreement(props.decisions)}>{(verdict) => <p class="mt-1 text-sm">{verdict()}</p>}</Show>
      </div>
    </Show>
  );
};

export default CompareTable;
