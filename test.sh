#!/bin/sh
set -eu
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || PY=python3
"$PY" scripts/bench.py all
