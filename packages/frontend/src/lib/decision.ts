import type { DecisionResult } from '../api/model';

/**
 * The selected candidate's row from a batch, or null when the batch has none.
 *
 * Every served candidate answers the same row in one response, so the single-result
 * card is a projection of that batch rather than a second request. A batch from a
 * registry that has since dropped the candidate yields null instead of a wrong row.
 */
export const rowFor = (decisions: readonly DecisionResult[], modelId: string | null): DecisionResult | null =>
  modelId === null ? null : (decisions.find((row) => row.model === modelId) ?? null);
