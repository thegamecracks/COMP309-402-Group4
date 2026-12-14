import { keepPreviousData, useQuery } from '@tanstack/solid-query';
import { type Accessor, createEffect, createSignal } from 'solid-js';
import { makeDecisionWithAllModels } from '../api/classification/classification';
import type { ComparisonRequest, DecisionBatch } from '../api/model';
import { sameRequest } from './features';

/**
 * How long a changed row waits before it is sent.
 *
 * A leading request goes out immediately, so a click or a select feels instant.
 * Everything that changes inside this window is coalesced into one trailing request
 * carrying the newest values, so dragging the hour slider sends nothing until it stops.
 */
export const PREDICT_COOLDOWN_MS = 250;

export interface AutoPredict {
  /** The batch for the row currently shown; suspends until the first one lands. */
  data: Accessor<DecisionBatch>;
  /** True until a batch exists at all, so a caller can show a first-load state. */
  isPending: Accessor<boolean>;
  /** True while a request is in flight, including the one behind the previous data. */
  isFetching: Accessor<boolean>;
  isError: Accessor<boolean>;
  error: Accessor<Error | null>;
}

/**
 * Posts the row to `POST /api/decisions/all` whenever it changes, on a cooldown.
 *
 * One request is in flight at a time: a row that changes mid-flight is sent when that
 * request settles, and only the newest row is kept, so the panel always ends on the
 * values it is showing. A row equal to the one already sent is not re-sent, because
 * `buildRequest` returns a fresh object on every read.
 */
export const useAutoPredict = (request: Accessor<ComparisonRequest | null>): AutoPredict => {
  // The row the query is keyed on. It trails `request` by the cooldown, and null keeps
  // the query disabled until a row is valid.
  const [queryRequest, setQueryRequest] = createSignal<ComparisonRequest | null>(null);
  let windowTimer: ReturnType<typeof setTimeout> | undefined;
  let sent: ComparisonRequest | null = null;
  let trailing: ComparisonRequest | null = null;

  const endWindow = () => {
    windowTimer = undefined;
    if (trailing === null || fetching()) return;
    const next = trailing;
    trailing = null;
    fire(next);
  };

  const fire = (next: ComparisonRequest) => {
    sent = next;
    setQueryRequest(next);
    clearTimeout(windowTimer);
    windowTimer = setTimeout(endWindow, PREDICT_COOLDOWN_MS);
  };

  const notify = (next: ComparisonRequest | null, fetching: boolean) => {
    if (next === null) {
      clearTimeout(windowTimer);
      windowTimer = undefined;
      trailing = null;
      sent = null;
      setQueryRequest(null);
      return;
    }
    // The row on screen is already this one, so there is nothing to send.
    if (sent !== null && sameRequest(next, sent)) {
      trailing = null;
      return;
    }
    // The settle re-runs this with the newest row, so a change mid-flight only has to
    // be remembered by `request` itself.
    if (fetching) return;
    if (windowTimer === undefined) {
      fire(next);
      return;
    }
    trailing = next;
  };

  const query = useQuery(() => {
    const body = queryRequest();
    return {
      queryKey: ['decision', body],
      queryFn: async () => {
        if (body === null) throw new Error('useAutoPredict: a disabled query ran');
        return (await makeDecisionWithAllModels(body)).data;
      },
      enabled: body !== null,
      // A row's decision cannot change while the registry is loaded, so a cache hit is
      // never stale; revisiting a row paints it without a request.
      staleTime: Number.POSITIVE_INFINITY,
      retry: false,
      placeholderData: keepPreviousData,
    };
  });

  // `fetchStatus` rather than `isFetching`: the derived flag suspends while the query
  // has no data, and this effect has to run before the first request exists.
  const fetching = () => query.fetchStatus === 'fetching';

  createEffect(
    () => ({ next: request(), fetching: fetching() }),
    ({ next, fetching }) => notify(next, fetching),
  );

  return {
    data: () => query.data,
    isPending: () => query.isPending,
    isFetching: fetching,
    isError: () => query.isError,
    error: () => query.error,
  };
};
