import { expect, test } from '@rstest/core';
import { cleanup, render, screen, waitFor } from '@solidjs/testing-library';
import { Errored } from '@solidjs/web';
import { keepPreviousData, QueryClient, QueryClientProvider, useQuery } from '@tanstack/solid-query';
import { createSignal } from 'solid-js';

/**
 * What `@tanstack/solid-query` 6.0.0-rc.6 actually does with `keepPreviousData`,
 * pinned so the client's panel can rely on it instead of on 5.x memory.
 *
 * Three findings this file records:
 *
 * 1. While the next key fetches, the previous data is served and the status is
 *    already `success`: `isPending` is false and `isFetching` is true. `data` is
 *    non-optional in 6.x — it suspends on the first fetch and throws on error —
 *    so a component must branch on `isPending` before reading it.
 * 2. `isPlaceholderData` is never true here. It is defined as `status === 'pending'
 *    && placeholder !== undefined`, and a placeholder is exactly what turns the
 *    status into `success`, so the panel dims on `isFetching` instead.
 * 3. A rejected `queryFn` throws from the query's own projection even when the
 *    component guards the read with `isError`. Without an `<Errored>` boundary
 *    that is an uncaught exception and Solid halts the reactive system
 *    (`[REACTIVITY_HALTED]`); `throwOnError: false` cannot suppress it, because
 *    the throw happens whenever the errored query has no data. With the boundary
 *    in place the component renders its own `isError` branch.
 */

interface ProbeProps {
  queryKey: string;
  queryFn: (key: string) => Promise<string>;
}

/** A query whose answers the test decides, read the way the panel reads it. */
const Probe = (props: ProbeProps) => {
  const query = useQuery(() => ({
    queryKey: ['semantics', props.queryKey],
    queryFn: () => props.queryFn(props.queryKey),
    retry: false,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  }));

  const phase = () => {
    if (query.isError) return 'error';
    if (query.isPending) return 'pending';
    return 'ready';
  };

  return (
    <Errored fallback={(error) => <span data-testid="phase">{`fallback: ${(error as Error).message}`}</span>}>
      <span data-testid="phase">{phase()}</span>
      <span data-testid="fetching">{query.isFetching ? 'fetching' : 'idle'}</span>
      <span data-testid="placeholder">{query.isPlaceholderData ? 'placeholder' : 'not-placeholder'}</span>
      <span data-testid="data">{query.isError ? 'none' : String(query.data)}</span>
    </Errored>
  );
};

const probe = (queryFn: (key: string) => Promise<string>) => {
  const [queryKey, setQueryKey] = createSignal('first');
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  render(() => (
    <QueryClientProvider client={client}>
      <Probe queryKey={queryKey()} queryFn={queryFn} />
    </QueryClientProvider>
  ));

  return { setQueryKey };
};

test('the previous data is served, and isFetching is the only change signal', async () => {
  const never = () => new Promise<string>(() => undefined);
  const { setQueryKey } = probe((key) => (key === 'first' ? Promise.resolve('A') : never()));

  expect(await screen.findByText('A')).toBeInTheDocument();

  setQueryKey('second');

  await waitFor(() => expect(screen.getByTestId('fetching')).toHaveTextContent('fetching'));
  expect(screen.getByTestId('phase')).toHaveTextContent('ready');
  expect(screen.getByTestId('data')).toHaveTextContent('A');
  expect(screen.getByTestId('placeholder')).toHaveTextContent('not-placeholder');

  cleanup();
});

test('a failed key reaches isError inside an Errored boundary', async () => {
  const { setQueryKey } = probe((key) => (key === 'first' ? Promise.resolve('A') : Promise.reject(new Error('boom'))));

  expect(await screen.findByText('A')).toBeInTheDocument();

  setQueryKey('second');

  await waitFor(() => expect(screen.getByTestId('phase')).toHaveTextContent('error'));
  expect(screen.getByTestId('data')).toHaveTextContent('none');
  expect(screen.getByTestId('fetching')).toHaveTextContent('idle');

  cleanup();
});
