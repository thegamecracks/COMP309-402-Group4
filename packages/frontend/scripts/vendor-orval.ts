#!/usr/bin/env bun
/**
 * Rebuild `vendored/` from a local orval checkout.
 *
 * The checkout must already be built (`bun run build:release`) at the pinned
 * commit. This copies each package's `dist/` (without source maps), strips the
 * now-dangling sourceMappingURL comments, drops dev-only metadata, and pins
 * `catalog:` specs to the versions in orval's root package.json.
 *
 * Usage:
 *   bun run scripts/vendor-orval.ts [path-to-orval]
 *
 * Defaults to $ORVAL_SOURCE or ~/Documents/GitHub/orval.
 */
import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

const PINNED_COMMIT = 'e8da3ceda63eea79a64736b8dcb44d82d937f818';
const PINNED_SUBJECT = 'fix(mock): keep global numberMin/numberMax inside the schema bound (#4724)';
const PINNED_DATE = '2026-12-09T16:05:11-05:00';

const sourceRoot = resolve(
  process.argv[2] ?? process.env.ORVAL_SOURCE ?? join(process.env.HOME ?? '', 'Documents/GitHub/orval'),
);
const destination = resolve(import.meta.dir, '..', 'vendored');

const run = (command: string, args: string[]) =>
  execFileSync(command, args, { cwd: sourceRoot, encoding: 'utf8' }).trim();

const commit = run('git', ['rev-parse', 'HEAD']);
if (commit !== PINNED_COMMIT) {
  throw new Error(
    `${sourceRoot} is at ${commit}, expected ${PINNED_COMMIT}.\nCheck out the pinned commit before vendoring.`,
  );
}

const packagesRoot = join(sourceRoot, 'packages');
const packageDirs = readdirSync(packagesRoot, { withFileTypes: true })
  .filter((entry) => entry.isDirectory() && existsSync(join(packagesRoot, entry.name, 'package.json')))
  .map((entry) => entry.name)
  .sort();

const missing = packageDirs.filter((dir) => !existsSync(join(packagesRoot, dir, 'dist')));
if (missing.length > 0) {
  throw new Error(
    `No dist/ for: ${missing.join(', ')}.\n` +
      `Build the checkout first: (cd ${sourceRoot} && bun install && bun run build:release)`,
  );
}

const rootPackage = JSON.parse(readFileSync(join(sourceRoot, 'package.json'), 'utf8')) as {
  catalog?: Record<string, string>;
  catalogs?: Record<string, Record<string, string>>;
};
const catalogs: Record<string, Record<string, string>> = {
  default: rootPackage.catalog ?? {},
  ...rootPackage.catalogs,
};

const resolveCatalog = (name: string, spec: string) => {
  if (!spec.startsWith('catalog:')) return spec;
  const catalogName = spec.slice('catalog:'.length) || 'default';
  const catalog = catalogs[catalogName];
  const version = catalog?.[name];
  if (!version) {
    throw new Error(`No ${catalogName} catalog entry for ${name} in ${sourceRoot}/package.json`);
  }
  return version;
};

const rewriteDependencies = (dependencies: Record<string, string> | undefined) =>
  Object.fromEntries(Object.entries(dependencies ?? {}).map(([name, spec]) => [name, resolveCatalog(name, spec)]));

const walk = function* (dir: string): Generator<string> {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) yield* walk(path);
    else yield path;
  }
};

const license = `${readFileSync(join(sourceRoot, 'LICENSE'), 'utf8').trimEnd()}\n`;

rmSync(destination, { recursive: true, force: true });
mkdirSync(destination, { recursive: true });

for (const dir of packageDirs) {
  const sourcePackage = JSON.parse(readFileSync(join(packagesRoot, dir, 'package.json'), 'utf8')) as Record<
    string,
    unknown
  > & {
    dependencies?: Record<string, string>;
    peerDependencies?: Record<string, string>;
  };

  const outDir = join(destination, dir);
  mkdirSync(outDir, { recursive: true });
  cpSync(join(packagesRoot, dir, 'dist'), join(outDir, 'dist'), {
    recursive: true,
    filter: (path) => !path.endsWith('.map'),
  });

  for (const file of walk(join(outDir, 'dist'))) {
    if (!/\.(?:mjs|cjs|js|mts|cts|ts)$/.test(file)) continue;
    const contents = readFileSync(file, 'utf8');
    const stripped = contents.replace(/^\/\/# sourceMappingURL=.*(?:\r?\n|$)/gm, '');
    if (stripped !== contents) writeFileSync(file, stripped);
  }

  delete sourcePackage.devDependencies;
  delete sourcePackage.scripts;
  sourcePackage.dependencies = rewriteDependencies(sourcePackage.dependencies);
  sourcePackage.peerDependencies = rewriteDependencies(sourcePackage.peerDependencies);
  sourcePackage.private = true;

  writeFileSync(join(outDir, 'package.json'), `${JSON.stringify(sourcePackage, null, 2)}\n`);
  writeFileSync(join(outDir, 'LICENSE'), license);
}

writeFileSync(join(destination, 'LICENSE'), license);

writeFileSync(
  join(destination, 'README.md'),
  `# Vendored orval

Built from [orval-labs/orval](https://github.com/orval-labs/orval) at commit
[\`${PINNED_COMMIT.slice(0, 7)}\`](https://github.com/orval-labs/orval/commit/${PINNED_COMMIT}).

- Version: 8.52.0
- Commit date: ${PINNED_DATE}
- Commit subject: ${PINNED_SUBJECT}

## Why

The published orval releases still generate Solid 1.x \`mergeProps\` imports for
\`solid-query\` clients, which do not exist in Solid 2.0. The fix is in
[orval-labs/orval#4711](https://github.com/orval-labs/orval/issues/4711) but is
not in a release yet (milestone 8.53.0). Bun 1.4.5 also cannot install this
monorepo from git, so the built packages are vendored here instead.

## What changed

- Only each package's \`dist/\` is copied; source maps are omitted and their
  dangling \`sourceMappingURL\` comments are stripped.
- \`devDependencies\` and \`scripts\` are removed.
- \`catalog:\` dependency specs are pinned to the versions in orval's root
  \`package.json\`.
- Every package is marked \`private\` and keeps its upstream MIT \`LICENSE\`.
- \`workspace:*\` dependencies are left intact: these directories are registered
  as workspaces in the repository root.

## Rebuilding

From the repository root:

\`\`\`sh
cd ~/Documents/GitHub/orval
git checkout ${PINNED_COMMIT}
bun install
bun run build:release
cd -
bun run --filter comp309-frontend vendor:orval ~/Documents/GitHub/orval
bun install
\`\`\`

The script verifies the checkout is at the pinned commit before copying.
`,
);

console.log(`Vendored ${packageDirs.length} orval packages into ${destination}`);
