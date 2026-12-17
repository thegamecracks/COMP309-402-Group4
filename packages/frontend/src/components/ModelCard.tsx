import { createMemo, For, Show } from 'solid-js';
import type { DecisionResult, ManifestModel, SampleRow } from '../api/model';
import { matchesLabel } from '../lib/rows';
import ErrorLine from './ErrorLine';
import LabelPill from './LabelPill';
import Spinner from './Spinner';

interface ModelCardProps {
  /** Every served candidate, in the manifest's grouped order. */
  candidates: readonly ManifestModel[];
  /** The batch answering the current row, or null before a prediction or after an error. */
  decisions: readonly DecisionResult[] | null;
  /** The test row the request still matches, or null when no expected answer applies. */
  row: SampleRow | null;
  loadingModels: boolean;
  /** True while a decision request is in flight, whether or not a batch is shown. */
  fetching: boolean;
  /** A models-query or decision-request error, reported beside the card. */
  error: string | null;
  /** True while the next batch is in flight, so only the predicted cells dim. */
  updating: boolean;
}

interface CandidateGroup {
  label: string;
  candidates: ManifestModel[];
}

const cell = 'border-b border-neutral-200 px-1 py-1 text-left align-top dark:border-neutral-800';

const groupByLabel = (candidates: readonly ManifestModel[]): CandidateGroup[] => {
  const groups: CandidateGroup[] = [];
  for (const candidate of candidates) {
    const group = groups.find((entry) => entry.label === candidate.label);
    if (group) group.candidates.push(candidate);
    else groups.push({ label: candidate.label, candidates: [candidate] });
  }
  return groups;
};

/**
 * The served candidate matrix: grouped by label, with each candidate's test average
 * precision, its cutoff, and — once a row is predicted — its probability
 * and normalized answer. A test row also tints each candidate's row green or red.
 */
const ModelCard = (props: ModelCardProps) => {
  const groups = createMemo(() => groupByLabel(props.candidates));
  const topCandidate = createMemo(() => props.candidates[0] ?? null);
  const topDecision = createMemo(() => {
    const top = topCandidate();
    if (top === null) return null;
    return props.decisions?.find((decision) => decision.model === top.id) ?? null;
  });
  const topMatch = createMemo(() => {
    const row = props.row;
    const top = topCandidate();
    if (row === null || top === null) return null;
    return matchesLabel(row, top.label, topDecision()?.decision ?? null);
  });

  const decisionFor = (id: string) => props.decisions?.find((decision) => decision.model === id) ?? null;

  const verdictFor = (candidate: ManifestModel) => {
    if (props.row === null) return null;
    return matchesLabel(props.row, candidate.label, decisionFor(candidate.id)?.decision ?? null);
  };

  const rowTint = (verdict: boolean | null) => {
    if (verdict === null) return '';
    return verdict ? 'bg-green-50 dark:bg-green-950/40' : 'bg-red-50 dark:bg-red-950/40';
  };

  return (
    <section
      aria-label="Models"
      class="pointer-events-auto flex max-h-[50vh] w-full flex-col gap-2 overflow-y-auto rounded-md border border-neutral-300 bg-white/95 p-3 shadow-lg dark:border-neutral-700 dark:bg-neutral-900/95"
    >
      <div class="flex items-center justify-between gap-2 text-sm font-semibold">
        <span>Models</span>
        <Show when={props.fetching}>
          <span class="flex items-center gap-2 text-xs font-normal text-neutral-500 dark:text-neutral-400">
            <Spinner />
            {props.updating ? 'Updating…' : 'Predicting…'}
          </span>
        </Show>
      </div>
      <Show when={props.row}>
        {(row) => (
          <div class="flex flex-col gap-1">
            <div class="flex items-center justify-between gap-2">
              <span class="text-sm font-semibold">Test row #{row().index}</span>
              <Show when={topMatch() !== null}>
                <span
                  class={[
                    'text-xs font-medium',
                    topMatch() ? 'text-green-700 dark:text-green-400' : 'text-red-700 dark:text-red-400',
                  ]}
                >
                  {topMatch() ? '✔ matches' : '✗ misses'}
                </span>
              </Show>
            </div>
            <div class="flex gap-1">
              <LabelPill name="VRU" on={row().VRU} active={topCandidate()?.label === 'VRU'} />
              <LabelPill name="BICYCLE" on={row().BICYCLE} active={topCandidate()?.label === 'BICYCLE'} />
            </div>
          </div>
        )}
      </Show>
      <Show
        when={!props.loadingModels}
        fallback={<p class="text-xs text-neutral-500 dark:text-neutral-400">Loading candidates…</p>}
      >
        <Show
          when={props.candidates.length > 0}
          fallback={
            <Show when={!props.error}>
              <p class="text-xs text-neutral-500 dark:text-neutral-400">No candidates.</p>
            </Show>
          }
        >
          <table class="w-full border-collapse text-xs">
            <thead>
              <tr class="text-neutral-500 dark:text-neutral-400">
                <th class={cell}>Candidate</th>
                <th class={cell}>AP</th>
                <th class={cell}>Cutoff</th>
                <th class={cell}>Probability</th>
                <th class={cell}>Answer</th>
              </tr>
            </thead>
            <For each={groups()}>
              {(group) => (
                <tbody>
                  <tr>
                    <th
                      colspan={5}
                      scope="colgroup"
                      class="border-b border-neutral-200 px-1 py-1 text-left text-xs font-semibold text-neutral-600 dark:border-neutral-800 dark:text-neutral-300"
                    >
                      {group.label}
                    </th>
                  </tr>
                  <For each={group.candidates}>
                    {(candidate) => {
                      const decision = () => decisionFor(candidate.id);
                      const verdict = () => verdictFor(candidate);
                      const probability = () => {
                        const current = decision();
                        return current === null ? '—' : current.probability.toFixed(3);
                      };
                      const answer = () => {
                        const current = decision();
                        if (current === null) return '—';
                        return current.decision === candidate.label ? 'yes' : 'no';
                      };
                      const predictedCell = () => `${cell} tabular-nums${props.updating ? ' opacity-60' : ''}`;

                      return (
                        <tr class={rowTint(verdict())}>
                          <td class={`${cell} font-mono break-all`}>{candidate.id}</td>
                          <td class={`${cell} whitespace-nowrap tabular-nums`}>
                            {candidate.metrics.average_precision.toFixed(3)}
                          </td>
                          <td class={`${cell} whitespace-nowrap tabular-nums`}>{candidate.threshold.toFixed(3)}</td>
                          <td class={predictedCell()}>{probability()}</td>
                          <td class={predictedCell()} title={decision()?.decision}>
                            {answer()}
                            <Show when={verdict() !== null}>
                              <span
                                role="img"
                                class={[
                                  'ml-1 font-medium',
                                  verdict() ? 'text-green-700 dark:text-green-400' : 'text-red-700 dark:text-red-400',
                                ]}
                                title={verdict() ? 'matches the row' : 'misses the row'}
                                aria-label={verdict() ? 'matches the row' : 'misses the row'}
                              >
                                {verdict() ? '✔' : '✗'}
                              </span>
                            </Show>
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </tbody>
              )}
            </For>
          </table>
        </Show>
      </Show>
      <Show when={props.error}>{(message) => <ErrorLine message={message()} />}</Show>
    </section>
  );
};

export default ModelCard;
