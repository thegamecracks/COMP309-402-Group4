// Run ./scripts/orval.sh or manually with `bun run orval`
// https://orval.dev/docs/guides/solid-query
import { camel } from '@orval/core';
import { defineConfig } from 'orval';

export default defineConfig({
  comp309: {
    input: {
      target: [
        'http://localhost:5000/api/openapi.json', // `uv run -m comp309.api`
        './openapi.json',
      ],
    },
    output: {
      target: 'src/api/predictions.ts',
      client: 'solid-query',
      schemas: 'src/api/model',
      mode: 'tags-split',
      // Relative by default: the built client is served by the API, so production
      // needs no URL config. Rsbuild defines PUBLIC_API_URL as the dev origin for
      // `rsbuild` and as '' for `rsbuild build`; set it yourself only to override.
      baseUrl: {
        runtime: "import.meta.env.PUBLIC_API_URL || ''",
      },
      // https://orval.dev/docs/reference/configuration/output#mock
      mock: true,
      tagsSplitDeduplication: true,
      clean: true,
      formatter: 'biome',
      httpClient: 'axios',
      override: {
        // // https://orval.dev/docs/guides/custom-axios/
        // mutator: {
        //   path: 'src/lib/api.ts',
        //   name: 'specApi',
        // },
        // // Infinite variants (useGetEventsInfinite & co.) for keyset-paginated
        // // lists — only endpoints with a `next` param get one.
        // // https://orval.dev/docs/guides/react-query#infinite-queries
        // query: {
        //   useInfinite: true,
        //   useInfiniteQueryParam: 'next',
        // },
        operationName: (operation) => {
          // FastAPI auto ids are "{handler}_{path}_{method}":
          // get_event_api_events__event_id__get -> "get_event"
          // orval uses the return verbatim for the function name and
          // pascal-cases it for types/hooks, so camel-case it here.
          return camel(operation.operationId?.split('_api_')[0] ?? '');
        },
        // https://orval.dev/docs/reference/configuration/output#type-generation-options
        useDates: false, // real Date objects need a response converter; keep strings
        useBigInt: true,
        useBrandedTypes: true, // NewType
        useNamedParameters: true,
        useDeprecatedOperations: false,
      },
    },
  },
});
