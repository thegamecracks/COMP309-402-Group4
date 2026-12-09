#!/usr/bin/env bash
# Usage: ./scripts/orval.sh
set -euox pipefail
(cd ../api && uv run -m comp309.api openapi > ../frontend/openapi.json)
bun install
bun run orval
