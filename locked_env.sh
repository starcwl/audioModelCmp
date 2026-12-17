# Sourced by init.sh and test.sh. The lock targets Linux x86-64 with glibc.
audio_lock_supported() {
    [[ "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]]
}
audio_uv() {
    local mode=$1 version=0.13.15 binary="$PWD/.cache/bin/uv"
    if command -v uv >/dev/null && [[ "$(uv --version | cut -d' ' -f2)" = "$version" ]]; then
        AUDIOCMP_UV=$(command -v uv)
    elif [[ -x "$binary" ]] && [[ "$("$binary" --version | cut -d' ' -f2)" = "$version" ]]; then
        AUDIOCMP_UV=$binary
    elif [[ "$mode" = install ]]; then
        local tmp url=https://files.pythonhosted.org/packages/3c/02/3b4eb5ec9e7fa1dc7d195a09e46dbc828ba671f728d7fe257ae6ec77c7b5/uv-0.13.15-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
        mkdir -p "$(dirname "$binary")"
        tmp=$(mktemp -d "$PWD/.cache/bin/.uv.XXXXXXXX")
        if ! (set -e
            curl -fLsS --retry 2 --connect-timeout 20 -o "$tmp/uv.whl" "$url" &&
            printf '%s  %s\n' 58264a947daa2a6da71cd7d63542c0cb3369e70aec905fa13d936d7c67c93b28 "$tmp/uv.whl" | sha256sum -c - &&
            "$AUDIOCMP_BOOTSTRAP_PYTHON" - "$tmp/uv.whl" "$tmp/uv" <<'PY'
import pathlib, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as wheel:
    member, = [n for n in wheel.namelist() if n.endswith(".data/scripts/uv")]
    pathlib.Path(sys.argv[2]).write_bytes(wheel.read(member))
PY
        ); then
            rm -rf "$tmp"
            return 2
        fi
        chmod +x "$tmp/uv"
        mv "$tmp/uv" "$binary"
        rm -rf "$tmp"
        AUDIOCMP_UV=$binary
    else
        echo "Locked uv executable missing. Rerun bash init.sh." >&2
        return 2
    fi
    export AUDIOCMP_UV
    export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
    export UV_CACHE_DIR="$PWD/.cache/uv-cache"
    export UV_LINK_MODE=hardlink
}
audio_sync() {
    local project=$1 envdir=$2 mode=$3 python=3.12.16
    shift 3
    local stamp="$envdir/.audiocmp-lock" fingerprint
    fingerprint=$(sha256sum "$project/uv.lock") || return
    fingerprint=${fingerprint%% *}
    if [[ "$mode" = check ]]; then
        [[ -f "$stamp" && "$(cat "$stamp")" = "$fingerprint" ]] || return 2
        UV_PROJECT_ENVIRONMENT="$envdir" "$AUDIOCMP_UV" sync --project "$project" --locked \
            --check --offline --python "$envdir/bin/python" "$@"
    else
        # Reuse an exact, already available interpreter; otherwise uv provisions it.
        if [[ "$("${AUDIOCMP_BOOTSTRAP_PYTHON}" -V)" = 'Python 3.12.16' ]]; then
            python=$(command -v "$AUDIOCMP_BOOTSTRAP_PYTHON")
        fi
        local options=()
        if [[ -x "$envdir/bin/python" ]] &&
           { [[ ! -f "$stamp" ]] || [[ "$(cat "$stamp")" != "$fingerprint" ]]; }; then
            options+=(--reinstall)
        fi
        UV_PROJECT_ENVIRONMENT="$envdir" "$AUDIOCMP_UV" sync --project "$project" --locked \
            --python "$python" "${options[@]}" "$@" || return
        printf '%s\n' "$fingerprint" > "$stamp"
    fi
}
