# Frontend

The client for the API, and the one part of the repository outside the uv workspace: Bun owns it,
and `uv sync` ignores this folder. `bun run build` writes the bundle that the Flask app serves at
`GET /` (see `docs/build/api.md`).

## Setup

Install [Bun](https://bun.sh/), then you can run the commands below:

```bash
bun install
# Build or run:
bun run dev
bun run build
bun run preview
# Tests:
bun run check
bun run format
bun run lint
bun run test
```

## Resources

Project management tools:

| Name                   | Description |
| ---------------------- | ----------- |
| [Bun](https://bun.sh/) | JS runtime  |

Runtime dependencies:

| Name                                           | Description      |
| ---------------------------------------------- | ---------------- |
| [Solid 2.0](https://www.solidjs.com/)          | UI library       |
| [Leaflet](https://leafletjs.com/examples.html) | Interactive maps |

Development tools:

| Name                                          | Description          |
| --------------------------------------------- | -------------------- |
| [Biome](https://biomejs.dev/)                 | Formatter and linter |
| [Rsbuild](https://rsbuild.rs)                 | Build tool           |
| [Rslint](https://rslint.rs/)                  | Linter               |
| [Rstest](https://rstest.rs/)                  | Test framework       |
| [TailwindCSS](https://tailwindcss.com/)       | CSS utility classes  |
| [TypeScript](https://www.typescriptlang.org/) | Strict typing        |
