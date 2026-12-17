#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
action=${1:?Pass init or test}; shift
case "$action" in init|test) ;; *) exit 2;; esac
if ! command -v docker >/dev/null || ! docker info >/dev/null 2>&1; then
    echo "Docker with a reachable daemon is required for --container. Native Linux x86-64 can also use bash init.sh without --container." >&2
    exit 2
fi
state="$PWD/.cache/container-state"
mkdir -p "$state"/{venv,cache} .venv
# Separate container environments and profiles from native ones.
iid="$state/iid"
if [[ "$action" = init ]]; then
    rm -f "$iid" "$iid.tmp"
    docker build --platform linux/amd64 --iidfile "$iid.tmp" .
    mv "$iid.tmp" "$iid"
elif [[ ! -s "$iid" ]]; then
    echo "Run bash init.sh --container first." >&2
    exit 2
fi
image=$(cat "$iid")
[[ "$image" =~ ^sha256:[a-f0-9]{64}$ ]] || { echo "Invalid local image ID." >&2; exit 2; }
args=(--rm --pull never --platform linux/amd64 --user "$(id -u):$(id -g)"
      --env HOME=/tmp --env "AUDIOCMP_CONTAINER_IMAGE=$image"
      --mount "type=bind,source=$PWD,target=/work"
      --mount "type=bind,source=$state/venv,target=/work/.venv"
      --mount "type=bind,source=$state/cache,target=/work/.cache")
if [[ "$action" = test ]]; then
    if [[ -n "${RIGHTNOW_WS_URL:-}" ]]; then
        args+=(--env RIGHTNOW_WS_URL --env RIGHTNOW_CASE_LIMIT --add-host host.docker.internal:host-gateway)
    else
        args+=(--network none)
    fi
fi
exec docker run "${args[@]}" "$image" bash "$action.sh" "$@"
