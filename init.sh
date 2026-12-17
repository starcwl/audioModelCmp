#!/bin/sh
set -eu
cd "$(dirname "$0")"

# Dependencies are managed by uv: pyproject.toml pins direct deps,
# uv.lock pins the full transitive closure with hashes.
# `uv sync --locked` installs exactly the locked builds on every machine
# and fails (without touching the lock) if pyproject.toml and uv.lock diverge.
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"; export PATH
  else
    echo "uv not found; installing it to ~/.local/bin ..." >&2
    if command -v curl >/dev/null 2>&1; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
      wget -qO- https://astral.sh/uv/install.sh | sh
    else
      echo "ERROR: uv is required and neither curl nor wget is available to install it." >&2
      echo "Install uv manually: https://docs.astral.sh/uv/getting-started/installation/" >&2
      exit 1
    fi
    PATH="$HOME/.local/bin:$PATH"; export PATH
    command -v uv >/dev/null 2>&1 || {
      echo "ERROR: uv install did not produce ~/.local/bin/uv." >&2
      echo "Install uv manually: https://docs.astral.sh/uv/getting-started/installation/" >&2
      exit 1
    }
  fi
fi
echo "[uv] $(uv --version)"

# --locked: strict mode, never re-resolve or rewrite uv.lock.
# If this fails with "lockfile needs to be updated", pyproject.toml was
# edited without re-locking: run `uv lock` deliberately and commit both.
# If it fails with "no wheel / no solution for this platform", your
# platform is outside the locked coverage (see README: Linux glibc>=2.28,
# x86_64/aarch64, Python 3.12-3.13; musl/Alpine and armv7l are not covered
# because onnxruntime/ctranslate2 ship no wheels for them).
uv sync --locked

uv run --locked --no-sync python scripts/init_env.py
