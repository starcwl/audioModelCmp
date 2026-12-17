# Sourced by init.sh. Install only missing prerequisites, and only with apt on Debian/Ubuntu.
audio_python_ok() {
    "$1" -c 'import ensurepip, sys, venv, hashlib; assert sys.version_info >= (3, 11); ensurepip.version(); assert hasattr(hashlib, "file_digest")' >/dev/null 2>&1
}

audio_system_deps() {
    local bin os_id="" os_like="" candidate
    local packages=() problems=() apt=(apt-get)
    for bin in ffmpeg curl tar bzip2; do
        if ! command -v "$bin" >/dev/null 2>&1; then
            packages+=("$bin")
            problems+=("$bin")
        fi
    done
    if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
        packages+=(coreutils)
        problems+=("sha256sum or shasum")
    fi

    AUDIOCMP_BOOTSTRAP_PYTHON=""
    # Honor an explicit interpreter. Otherwise prefer the existing Python when usable.
    if [ -n "${AUDIOCMP_PYTHON:-}" ]; then
        if ! audio_python_ok "$AUDIOCMP_PYTHON"; then
            printf 'AUDIOCMP_PYTHON=%s must be Python 3.11+ with venv and ensurepip.\n' "$AUDIOCMP_PYTHON" >&2
            return 2
        fi
        AUDIOCMP_BOOTSTRAP_PYTHON=$AUDIOCMP_PYTHON
    else
        for candidate in python3 python3.12 python3.11 /usr/bin/python3; do
            if audio_python_ok "$candidate"; then
                AUDIOCMP_BOOTSTRAP_PYTHON=$candidate
                break
            fi
        done
        if [ -z "$AUDIOCMP_BOOTSTRAP_PYTHON" ]; then
            packages+=(python3-venv)
            problems+=("Python 3.11+ with venv/ensurepip")
        fi
    fi

    if [ "$(uname -s)" = Linux ] && [ -r /etc/os-release ]; then
        read -r os_id os_like < <(
            . /etc/os-release
            printf '%s %s\n' "${ID:-}" "${ID_LIKE:-}"
        )
    fi
    case " $os_id $os_like " in
        *" debian "*|*" ubuntu "*)
            if [ ! -s /etc/ssl/certs/ca-certificates.crt ] &&
                [ -z "${CURL_CA_BUNDLE:-}${SSL_CERT_FILE:-}${SSL_CERT_DIR:-}" ]; then
                packages+=(ca-certificates)
                problems+=("CA certificates")
            fi
            ;;
    esac
    if [ "${#problems[@]}" -gt 0 ]; then
        if [ "${AUDIOCMP_NO_SYSTEM_INSTALL:-0}" = 1 ]; then
            printf 'Missing prerequisites (system install disabled): %s\n' "${problems[*]}" >&2
            return 2
        fi
        case " $os_id $os_like " in
            *" debian "*|*" ubuntu "*) ;;
            *)
                printf 'Install these prerequisites first (auto-install requires Debian/Ubuntu with apt): %s\n' "${problems[*]}" >&2
                return 2
                ;;
        esac
        if ! command -v apt-get >/dev/null 2>&1; then
            printf 'apt-get unavailable. Install these prerequisites first: %s\n' "${problems[*]}" >&2
            return 2
        fi
        if [ "$EUID" -ne 0 ]; then
            if ! command -v sudo >/dev/null 2>&1; then
                printf 'Run initialization as root, or install with apt-get: %s\n' "${packages[*]}" >&2
                return 2
            fi
            apt=(sudo apt-get)
        fi
        printf 'Installing missing system packages: %s\n' "${packages[*]}"
        if ! "${apt[@]}" update || ! "${apt[@]}" install -y --no-install-recommends "${packages[@]}"; then
            printf 'System package installation failed. Check apt networking and permissions, then rerun init.sh.\n' >&2
            return 2
        fi
        if [ -z "$AUDIOCMP_BOOTSTRAP_PYTHON" ]; then
            for candidate in python3 python3.12 python3.11 /usr/bin/python3; do
                if audio_python_ok "$candidate"; then
                    AUDIOCMP_BOOTSTRAP_PYTHON=$candidate
                    break
                fi
            done
        fi
    fi
    for bin in ffmpeg curl tar bzip2; do
        command -v "$bin" >/dev/null 2>&1 || { printf 'Missing executable after setup: %s\n' "$bin" >&2; return 2; }
    done
    if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
        printf 'Missing SHA-256 utility after setup.\n' >&2
        return 2
    fi
    if [ -z "$AUDIOCMP_BOOTSTRAP_PYTHON" ]; then
        printf 'No usable Python 3.11+ found. Install Python 3.11/3.12 with venv, then set AUDIOCMP_PYTHON=python3.12 and rerun.\n' >&2
        return 2
    fi
    export AUDIOCMP_BOOTSTRAP_PYTHON
}
