# Frontend

The Solid 2.0 client for the API, and the one part of the repository outside the uv workspace.

## Commands

When running from repository root:

```sh
bun install
bun run --filter comp309-frontend <script>
```

When running inside this project directory, you can use `bun run <script>`.

To embed the frontend into the FastAPI app, use `bun run --filter comp309-frontend build`.

To regenerate the Orval API client under `src/api/`, use `bun run --filter comp309-frontend orval:generate`.
Do this whenever the FastAPI app's `openapi.json` schema changes.

> [!NOTE]
>
> `src/lib/api.ts` holds the error unwrapping FastAPI's validation body needs. Every request,
> including the node list and the box the map draws, goes through a generated hook.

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
