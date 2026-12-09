import { render } from '@solidjs/web';
import { QueryClient, QueryClientProvider } from '@tanstack/solid-query';
import App from './App';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // The API is local and the demo shows its failures, so a retry only delays
      // the error line; a refetch on focus would also re-run a page's queries
      // every time the presenter switches windows.
      retry: false,
      refetchOnWindowFocus: false,
    },
  },
});

const root = document.getElementById('root');
if (root) {
  render(
    () => (
      <QueryClientProvider client={queryClient}>
        <App />
      </QueryClientProvider>
    ),
    root,
  );
}
