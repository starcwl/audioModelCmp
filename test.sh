#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" = --container ]]; then
    shift
    exec bash container_run.sh test "$@"
fi
if [ ! -f .cache/environment ] || [ ! -x .venv/bin/python ] || [ ! -f .cache/profile ]; then
    echo "Run bash init.sh first." >&2; exit 2
fi
kind=$(cat .cache/environment)
if [[ "$kind" = locked-native || "$kind" = locked-container ]]; then
    if [[ "$kind" = locked-container && -z "${AUDIOCMP_CONTAINER_IMAGE:-}" ]]; then
        echo "Use bash test.sh --container for this environment." >&2
        exit 2
    fi
    source ./locked_env.sh
    audio_uv check
    groups=()
    if [[ "$(cat .cache/profile)" = --full ]]; then groups+=(--group full); fi
    if ! audio_sync "$PWD" "$PWD/.venv" check "${groups[@]}" ||
       { [[ "$(cat .cache/profile)" = --full ]] &&
           ! audio_sync "$PWD/lock/jev" "$PWD/.cache/jev-venv" check; }; then
        echo "Locked environment has changed. Rerun bash init.sh." >&2
        exit 2
    fi
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec .venv/bin/python run.py "$@"
