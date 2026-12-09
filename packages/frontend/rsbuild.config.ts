import { defineConfig } from '@rsbuild/core';
import { pluginSolid } from '@rsbuild/plugin-solid';
import { pluginTailwindcss } from '@rsbuild/plugin-tailwindcss';

// In dev the client calls the API through this proxy, so the two halves run as
// separate processes with no CORS config (docs/build/api.md). Override with API_ORIGIN.
const apiOrigin = process.env.API_ORIGIN ?? 'http://127.0.0.1:5000';

interface ProxyResponse {
  headersSent?: boolean;
  writeHead?: (status: number, headers?: Record<string, string>) => void;
  end?: (body?: string) => void;
}

// The client shows "API offline" on its own, so a refused connection while the FastAPI
// app is down stays quiet instead of printing a red HPM stack per page load.
const onProxyError = (err: unknown, _req: unknown, res: unknown) => {
  if ((err as { code?: string }).code === 'ECONNREFUSED') {
    const r = res as ProxyResponse;
    if (r.writeHead && r.end && !r.headersSent) {
      r.writeHead(503, { 'Content-Type': 'application/json' });
      r.end('{"message":"API offline"}');
    }
    return;
  }
  console.error('[proxy]', err);
};

const proxy = Object.fromEntries(
  ['/health', '/nodes', '/predict', '/api'].map((path) => [
    path,
    { target: apiOrigin, changeOrigin: true, on: { error: onProxyError } },
  ]),
);

// Docs: https://rsbuild.rs/config/
export default defineConfig({
  plugins: [pluginSolid(), pluginTailwindcss()],
  html: {
    title: 'VRU collision classifier',
    // Apply the saved theme before first paint so there is no flash.
    tags: [
      {
        tag: 'script',
        head: true,
        append: false,
        children:
          "try{var m=localStorage.getItem('comp309-theme'),d=m==='dark'||(m!=='light'&&matchMedia('(prefers-color-scheme: dark)').matches);document.documentElement.classList.toggle('dark',d)}catch(e){}",
      },
    ],
  },
  server: { proxy },
});
