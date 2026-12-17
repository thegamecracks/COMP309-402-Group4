import { defineConfig } from '@rsbuild/core';
import { pluginSolid } from '@rsbuild/plugin-solid';
import { pluginTailwindcss } from '@rsbuild/plugin-tailwindcss';
import { themeBootstrapScript } from './src/lib/theme';

// Dev talks to a separately running `uv run comp309-api`; the build posts to its
// own origin because the FastAPI app serves the bundle (docs/build/api.md).
const devApiOrigin = 'http://localhost:8000';

// Docs: https://rsbuild.rs/config/
export default defineConfig(({ command }) => {
  const apiBaseUrl = process.env.PUBLIC_API_URL ?? (command === 'dev' ? devApiOrigin : '');

  return {
    plugins: [pluginSolid(), pluginTailwindcss()],
    source: {
      // The generated client reads this at runtime; define it per mode so the
      // dev server calls the API directly and the build stays relative.
      define: {
        'import.meta.env.PUBLIC_API_URL': JSON.stringify(apiBaseUrl),
      },
    },
    html: {
      title: 'Pedestrian Safety Indicators',
      // Apply the saved theme before first paint so there is no flash.
      tags: [
        {
          tag: 'script',
          head: true,
          append: false,
          children: themeBootstrapScript(),
        },
      ],
    },
    output: {
      // The API mounts this directory at `GET /`.
      distPath: { root: '../api/src/comp309/api/frontend' },
      // Only the build owns this directory; a dev server writes to memory and must
      // not wipe the bundle the API is already serving.
      cleanDistPath: command === 'build' ? { enable: true, keep: [/\.gitkeep$/] } : false,
    },
  };
});
