import { For, Show } from 'solid-js';
import type { ManifestModel } from '../api/model';
import type { CandidateDecision } from '../lib/contract';
import { asCompared, type CompareState } from '../lib/predict-state';

const cell = 'border-b border-neutral-200 px-1 py-0.5 text-left align-top dark:border-neutral-800';

/** How the candidate set votes, or null while the scaffold sends no decisions. */
const agreement = (decisions: CandidateDecision[]): string | null => {
  const verdicts = new Set(
    decisions.map((row) => row.decision).filter((decision): decision is string => decision !== null),
  );
  if (verdicts.size === 1) return `All candidates agree: ${[...verdicts][0]}`;
  if (verdicts.size > 1) return 'Candidates disagree.';
  return null;
};

/** One row per candidate, so the demo can read where the matrix agrees. */
const CompareTable = (props: { state: CompareState; candidates: ManifestModel[] }) => {
  const labelOf = (id: string) => props.candidates.find((candidate) => candidate.id === id)?.label ?? id;

  return (
    <Show when={asCompared(props.state)} keyed>
      {(state) => (
        <div class="rounded-md border border-neutral-200 p-3 dark:border-neutral-800">
          <div class="mb-1 text-sm font-semibold">All candidates</div>
          <table class="w-full border-collapse text-sm">
            <thead>
              <tr class="text-xs text-neutral-500 dark:text-neutral-400">
                <th class={cell}>Candidate</th>
                <th class={cell}>Decision</th>
                <th class={cell}>Probability</th>
                <th class={cell}>Cutoff</th>
              </tr>
            </thead>
            <tbody>
              <For each={state.decisions}>
                {(row) => (
                  <tr>
                    <td class={cell}>{labelOf(row.model)}</td>
                    <td class={cell}>{row.decision ?? '—'}</td>
                    <td class={`${cell} tabular-nums`}>{(row.probability ?? row.value)?.toFixed(3) ?? '—'}</td>
                    <td class={`${cell} tabular-nums`}>{row.threshold?.toFixed(3) ?? '—'}</td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
          <Show when={agreement(state.decisions)}>{(verdict) => <p class="mt-1 text-sm">{verdict()}</p>}</Show>
          {/* The scaffold answers one float per candidate; the envelope adds these. */}
          <Show when={state.decisions.some((row) => row.decision === null)}>
            <p class="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
              The scaffold returns one value per candidate; the decision, probability, and cutoff arrive with the
              documented envelope.
            </p>
          </Show>
        </div>
      )}
    </Show>
  );
};

export default CompareTable;
