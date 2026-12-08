import { defineConfig } from '@rsbuild/core';
import { pluginSolid } from '@rsbuild/plugin-solid';
import { pluginTailwindcss } from '@rsbuild/plugin-tailwindcss';

// In dev the client calls the API through this proxy, so the two halves run as
// separate processes with no CORS config (docs/build/api.md). Override with API_ORIGIN.
const apiOrigin = process.env.API_ORIGIN ?? 'http://127.0.0.1:5000';
const proxy = Object.fromEntries(
  ['/health', '/nodes', '/predict'].map((path) => [path, { target: apiOrigin, changeOrigin: true }]),
);

// Docs: https://rsbuild.rs/config/
export default defineConfig({
  plugins: [pluginSolid(), pluginTailwindcss()],
  html: { title: 'VRU collision classifier' },
  server: { proxy },
});
