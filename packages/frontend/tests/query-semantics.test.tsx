import { afterEach, expect, test } from '@rstest/core';
import { cleanup, render, screen, waitFor } from '@solidjs/testing-library';
import { Errored } from '@solidjs/web';
import { keepPreviousData, QueryClient, QueryClientProvider, useQuery } from '@tanstack/solid-query';
import { createSignal } from 'solid-js';

/**
 * What `@tanstack/solid-query` 6.0.0-rc.6 actually does, pinned so the client can rely
 * on it instead of on 5.x memory.
 *
 * Three findings this file records:
 *
 * 1. `placeholderData: keepPreviousData` does nothing in this binding. It calls the
 *    callback with no arguments (`H=e=>{let t=e.placeholderData;if(t!==void 0)return
 *    typeof t==`function`?t():t}`), so `keepPreviousData(undefined)` is undefined: a
 *    new key has `isPending` true. The previous text only appears to stay on screen
 *    because reading `data` suspends and suspension holds the last render. The panel
 *    keeps its previous batch in a signal instead.
 * 2. `isPlaceholderData` is therefore never true, and `data` is non-optional in 6.x —
 *    it suspends on the first fetch and throws on error — so a component must branch
 *    on `isPending` before reading it. `fetchStatus` is the only in-flight signal that
 *    does not suspend.
 * 3. A rejected `queryFn` throws from the query's own projection even when the
 *    component guards the read with `isError`. Without an `<Errored>` boundary that is
 *    an uncaught exception and Solid halts the reactive system (`[REACTIVITY_HALTED]`);
 *    `throwOnError: false` cannot suppress it, because the throw happens whenever the
 *    errored query has no data. With the boundary in place the component renders its
 *    own `isError` branch.
 */

interface ProbeProps {
  queryKey: string;
  queryFn: (key: string) => Promise<string>;
}

/** A query whose answers the test decides, read without any suspending accessor. */
const Probe = (props: ProbeProps) => {
  const query = useQuery(() => ({
    queryKey: ['semantics', props.queryKey],
    queryFn: () => props.queryFn(props.queryKey),
    retry: false,
    staleTime: Infinity,
    placeholderData: keepPreviousData,
  }));

  return (
    <Errored fallback={(error) => <span data-testid="phase">{`fallback: ${(error as Error).message}`}</span>}>
      <span data-testid="phase">{query.isError ? 'error' : query.isPending ? 'pending' : 'ready'}</span>
      <span data-testid="fetching">{query.fetchStatus === 'fetching' ? 'fetching' : 'idle'}</span>
      <span data-testid="placeholder">{query.isPlaceholderData ? 'placeholder' : 'not-placeholder'}</span>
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

afterEach(cleanup);

test('keepPreviousData does not keep the previous key data', async () => {
  const never = () => new Promise<string>(() => undefined);
  const { setQueryKey } = probe((key) => (key === 'first' ? Promise.resolve('A') : never()));

  await waitFor(() => expect(screen.getByTestId('phase')).toHaveTextContent('ready'));

  setQueryKey('second');

  await waitFor(() => expect(screen.getByTestId('phase')).toHaveTextContent('pending'));
  expect(screen.getByTestId('fetching')).toHaveTextContent('fetching');
  expect(screen.getByTestId('placeholder')).toHaveTextContent('not-placeholder');
});

test('a failed key reaches isError inside an Errored boundary', async () => {
  const { setQueryKey } = probe((key) => (key === 'first' ? Promise.resolve('A') : Promise.reject(new Error('boom'))));

  await waitFor(() => expect(screen.getByTestId('phase')).toHaveTextContent('ready'));

  setQueryKey('second');

  await waitFor(() => expect(screen.getByTestId('phase')).toHaveTextContent('error'));
  expect(screen.getByTestId('fetching')).toHaveTextContent('idle');
});
