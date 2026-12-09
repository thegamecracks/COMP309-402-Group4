# Vendored orval

Built from [orval-labs/orval](https://github.com/orval-labs/orval) at commit
[`e8da3ce`](https://github.com/orval-labs/orval/commit/e8da3ceda63eea79a64736b8dcb44d82d937f818).

- Version: 8.52.0
- Commit date: 2026-12-09T16:05:11-05:00
- Commit subject: fix(mock): keep global numberMin/numberMax inside the schema bound (#4724)

## Why

The published orval releases still generate Solid 1.x `mergeProps` imports for
`solid-query` clients, which do not exist in Solid 2.0. The fix is in
[orval-labs/orval#4711](https://github.com/orval-labs/orval/issues/4711) but is
not in a release yet (milestone 8.53.0). Bun 1.4.5 also cannot install this
monorepo from git, so the built packages are vendored here instead.

## What changed

- Only each package's `dist/` is copied; source maps are omitted and their
  dangling `sourceMappingURL` comments are stripped.
- `devDependencies` and `scripts` are removed.
- `catalog:` dependency specs are pinned to the versions in orval's root
  `package.json`.
- Every package is marked `private` and keeps its upstream MIT `LICENSE`.
- `workspace:*` dependencies are left intact: these directories are registered
  as workspaces in the repository root.

## Rebuilding

From the repository root:

```sh
cd ~/Documents/GitHub/orval
git checkout e8da3ceda63eea79a64736b8dcb44d82d937f818
bun install
bun run build:release
cd -
bun run --filter comp309-frontend vendor:orval ~/Documents/GitHub/orval
bun install
```

The script verifies the checkout is at the pinned commit before copying.
