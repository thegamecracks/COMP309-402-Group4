# Frontend

The Solid 2.0 client for the API, and the one part of the repository outside the uv workspace.
`bun run --filter comp309-frontend build` writes the bundle to
`../api/src/comp309/api/frontend/`, which the FastAPI app serves at `GET /`; the contract it
exercises is `../../docs/build/api.md`.

## Commands

Install once from the repository root (`bun install`), then run any script in `package.json` from
the root as `bun run --filter comp309-frontend <script>`, or here as `bun run <script>`.

`prek run --all-files` from the root runs this package's hooks — install, check, lint, typecheck,
and test — as a project of its own, so `.pre-commit-config.yaml` is the list of gates and this file
does not repeat it.

## Generated client

`src/api/` is Orval output, not source: the hooks and the models under `src/api/model/` come from
`openapi.json`, which the API writes and `bun run --filter comp309-frontend orval:generate`
regenerates beside them. A hand edit there is lost on the next run, so a route or envelope change
starts in `packages/api/`, and the regenerated files are committed with it. `src/lib/api.ts` holds
the one request still written by hand — the node list the map fetches — plus the error unwrapping
FastAPI's validation body needs.

## Library docs

- Bun: https://bun.com/llms.txt
- Orval: https://orval.dev/llms.txt
- Rsbuild: https://rsbuild.rs/llms.txt
- Rspack: https://rspack.rs/llms.txt
- Rslint: https://rslint.rs/llms.txt
- Solid: https://docs.solidjs.com/llms.txt
- TanStack Query: https://tanstack.com/query/latest/llms.txt

## Skills

- Configuring, building, or debugging Rsbuild: `.agents/skills/rsbuild-best-practices/SKILL.md`
- Writing, running, or debugging Rstest tests: `.agents/skills/rstest-best-practices/SKILL.md`

`.agents/skills` is pinned by `skills-lock.json`; reinstall them rather than editing them.

## Solid 2.0

Solid 2.0 (`solid-js` 2.x, DOM APIs in `@solidjs/web`) — not React, and not 1.x. Both priors are
the dominant bug source here. Read `node_modules/solid-js/skills/solid-2.0/SKILL.md` before writing
or reviewing Solid code, and take every 1.x or React habit to the "What changed from 1.x" list in
`node_modules/solid-js/CHEATSHEET.md`. That list, not memory, decides whether a name exists.

Three rules that break silently when missed:

- Props are read, never destructured: `props.name` inside JSX, a memo, or an effect.
  `function Comp({ name })` loses reactivity. Pass values, not accessors: `<Child count={count()} />`.
- `createEffect(compute, apply)` takes two functions. The first reads reactive values and returns a
  result; the second receives it and performs side effects. One argument is an error.
- Stores are written through the draft: `setStore(s => { s.user.name = "Ada" })`. There are no path
  setters and no `produce`.

Read reactive values inside JSX, a memo, or an effect, never at the top of a component body, and
write a signal or store from event handlers, `onSettled`, or actions.

A console warning with a bracketed code, such as `[REACTIVE_WRITE_IN_OWNED_SCOPE]`, is a defect:
repair it from `node_modules/solid-js/skills/reactivity-diagnostics/SKILL.md`, which maps every
code to its cause. Severity `error` codes mean broken behaviour; `warn` codes mean code that works
but is structurally wrong or expensive. Suppressing one hides the only sign of the bug.

Server components and slots: `node_modules/@solidjs/web/skills/server-components/SKILL.md`, when
the client grows an SSR entry.
