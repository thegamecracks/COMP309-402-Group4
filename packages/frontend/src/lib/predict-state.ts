import type { DecisionResult } from '../api/model/decisionResult';
import type { CandidateDecision } from './contract';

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

/** The compare-all run: every candidate's row, or the failure that replaced it. */
export type CompareState =
  | { kind: 'idle' }
  | { kind: 'busy' }
  | { kind: 'done'; decisions: CandidateDecision[] }
  | { kind: 'failed'; message: string };

/** The compare run's `done` member as a nullable value, for a keyed `Show`. */
export const asCompared = (state: CompareState) => (state.kind === 'done' ? state : null);

/** The compare run's `failed` member as a nullable value, for a keyed `Show`. */
export const asCompareFailed = (state: CompareState) => (state.kind === 'failed' ? state : null);

export const isBusy = (state: PredictState | CompareState) => state.kind === 'busy';
