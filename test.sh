#!/bin/sh
set -eu
cd "$(dirname "$0")"
if command -v uv >/dev/null 2>&1 || [ -x "$HOME/.local/bin/uv" ]; then
  PATH="$HOME/.local/bin:$PATH"; export PATH
  # --locked --no-sync: run in the env `make init` built; never re-resolve,
  # never silently install/upgrade anything at test time.
  exec uv run --locked --no-sync python scripts/bench.py all
fi
echo "ERROR: uv not found. Run 'make init' first (it installs uv if needed)." >&2
exit 1
