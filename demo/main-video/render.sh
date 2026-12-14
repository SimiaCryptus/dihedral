#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$DIR/../../../../.." && pwd)"

resolve_hyperframes() {
  if command -v hyperframes >/dev/null 2>&1; then
    echo "hyperframes"
    return 0
  fi

  local cached
  cached="$(ls -t "$HOME"/.npm/_npx/*/node_modules/.bin/hyperframes 2>/dev/null | head -n 1 || true)"
  if [ -n "$cached" ] && [ -x "$cached" ]; then
    echo "$cached"
    return 0
  fi

  local plugin_cli="$REPO_ROOT/Games/.agents/skills/hyperframes/scripts/plugin-cli.mjs"
  if [ -f "$plugin_cli" ]; then
    echo "node $plugin_cli"
    return 0
  fi

  echo "ERROR: Could not locate hyperframes CLI." >&2
  return 1
}

HF_CMD="$(resolve_hyperframes)"

cd "$DIR"
node build-composition.mjs
$HF_CMD check --json
OUT_PATH="$(node -e 'console.log(JSON.parse(require("fs").readFileSync("trailer.config.json","utf8")).outputPath || "../demo.mp4")')"
$HF_CMD render --output "$OUT_PATH"
echo "[main-video] Rendered $OUT_PATH"
