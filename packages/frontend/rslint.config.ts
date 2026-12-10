import { defineConfig, globalIgnores, js, ts } from '@rslint/core';

export default defineConfig([
  globalIgnores(['dist/**', 'node_modules/**', 'vendored/**']),
  { ignores: ['src/api/**'] },
  js.configs.recommended,
  ts.configs.recommended,
]);
