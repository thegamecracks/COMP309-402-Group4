import type { DecisionResult } from '../api/model/decisionResult';

/** One state for the whole submission: no "busy with a stale result" combinations. */
export type PredictState =
  | { kind: 'idle' }
  | { kind: 'busy' }
  | { kind: 'done'; result: DecisionResult }
  | { kind: 'failed'; message: string };

export const IDLE: PredictState = { kind: 'idle' };

/** The `done` member as a nullable value, so a keyed `Show` can narrow it. */
export const asDone = (state: PredictState) => (state.kind === 'done' ? state : null);

/** The `failed` member as a nullable value, so a keyed `Show` can narrow it. */
export const asFailed = (state: PredictState) => (state.kind === 'failed' ? state : null);

export const isBusy = (state: PredictState) => state.kind === 'busy';
