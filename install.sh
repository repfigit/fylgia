#!/usr/bin/env sh
set -eu

REPO="repfigit/fylgia"
DEFAULT_VERSION="v0.1.0"
DRY_RUN=0

for arg in "$@"; do
    case "$arg" in
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            cat <<'EOF'
Install Fylgia (https://github.com/repfigit/fylgia)

Usage:
  install.sh [--dry-run]

Environment variables:
  FYLGIA_VERSION      Release tag to install (default: latest GitHub release, fallback v0.1.0)
  FYLGIA_INSTALL_DIR  Destination directory (default: $HOME/.local/bin)
EOF
            exit 0
            ;;
        *)
            printf 'error: unknown argument: %s\n' "$arg" >&2
            exit 1
            ;;
    esac
done

OS_RAW=$(uname -s 2>/dev/null || printf 'unknown')
ARCH_RAW=$(uname -m 2>/dev/null || printf 'unknown')

case "$OS_RAW" in
    Linux)
        OS_TARGET="unknown-linux-musl"
        ;;
    Darwin)
        OS_TARGET="apple-darwin"
        ;;
    MINGW*|MSYS*|CYGWIN*|Windows_NT)
        printf 'error: native Windows binaries are not supported yet (%s).\n' "$OS_RAW" >&2
        printf 'Run Fylgia inside WSL2 instead:\n' >&2
        printf '  wsl --install\n' >&2
        printf 'Then inside your WSL2 Linux shell run:\n' >&2
        printf '  curl -fsSL https://raw.githubusercontent.com/%s/main/install.sh | sh\n' "$REPO" >&2
        exit 1
        ;;
    *)
        printf 'error: unsupported operating system: %s\n' "$OS_RAW" >&2
        printf 'Fylgia ships prebuilt binaries for Linux (x86_64/aarch64 musl) and macOS (x86_64/aarch64).\n' >&2
        printf 'If you are on Windows, please run Fylgia inside WSL2.\n' >&2
        exit 1
        ;;
esac

case "$ARCH_RAW" in
    x86_64|amd64)
        ARCH_TARGET="x86_64"
        ;;
    aarch64|arm64)
        ARCH_TARGET="aarch64"
        ;;
    *)
        printf 'error: unsupported CPU architecture: %s\n' "$ARCH_RAW" >&2
        printf 'Supported architectures: x86_64 (amd64), aarch64 (arm64).\n' >&2
        exit 1
        ;;
esac

TARGET="${ARCH_TARGET}-${OS_TARGET}"

resolve_version() {
    if [ -n "${FYLGIA_VERSION:-}" ]; then
        case "$FYLGIA_VERSION" in
            v*) printf '%s\n' "$FYLGIA_VERSION" ;;
            *) printf 'v%s\n' "$FYLGIA_VERSION" ;;
        esac
        return 0
    fi

    if command -v curl >/dev/null 2>&1; then
        api_json=$(curl -fsSL --connect-timeout 3 --max-time 5 \
            -H "Accept: application/vnd.github+json" \
            "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null || true)
        tag=$(printf '%s' "$api_json" | tr ',' '\n' | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)
        if [ -n "$tag" ]; then
            printf '%s\n' "$tag"
            return 0
        fi
    fi

    printf '%s\n' "$DEFAULT_VERSION"
}

TAG=$(resolve_version)
ARCHIVE="fylgia-${TAG}-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
TARBALL_URL="${BASE_URL}/${ARCHIVE}"
SHA256_URL="${TARBALL_URL}.sha256"
INSTALL_DIR="${FYLGIA_INSTALL_DIR:-${HOME}/.local/bin}"
INSTALL_PATH="${INSTALL_DIR}/fylgia"

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'Dry run (no files downloaded or written):\n'
    printf '  Target:       %s\n' "$TARGET"
    printf '  Version:      %s\n' "$TAG"
    printf '  Tarball URL:  %s\n' "$TARBALL_URL"
    printf '  SHA-256 URL:  %s\n' "$SHA256_URL"
    printf '  Install path: %s\n' "$INSTALL_PATH"
    exit 0
fi

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        printf 'error: required command not found: %s\n' "$1" >&2
        exit 1
    fi
}

need_cmd curl
need_cmd tar

if command -v sha256sum >/dev/null 2>&1; then
    SHA_CMD="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
    SHA_CMD="shasum -a 256"
else
    printf 'error: sha256sum or shasum is required to verify SHA-256 checksums\n' >&2
    exit 1
fi

TMP_DIR=""
cleanup() {
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR"
    fi
}
trap cleanup EXIT INT TERM

TMP_DIR=$(mktemp -d 2>/dev/null || mktemp -d -t fylgia-install)

printf 'Downloading %s (%s)...\n' "$ARCHIVE" "$TAG"
curl -fsSL -o "${TMP_DIR}/${ARCHIVE}" "$TARBALL_URL"
curl -fsSL -o "${TMP_DIR}/${ARCHIVE}.sha256" "$SHA256_URL"

EXPECTED_SHA=""
IFS=' 	' read -r EXPECTED_SHA _rest < "${TMP_DIR}/${ARCHIVE}.sha256" || true
EXPECTED_SHA=$(printf '%s' "$EXPECTED_SHA" | tr -d '\r\n' | tr 'A-F' 'a-f')

case "$EXPECTED_SHA" in
    *[!0-9a-f]*|"")
        printf 'error: malformed SHA-256 checksum file\n' >&2
        exit 1
        ;;
esac
if [ "${#EXPECTED_SHA}" -ne 64 ]; then
    printf 'error: invalid SHA-256 digest length\n' >&2
    exit 1
fi

SHA_OUT=$($SHA_CMD "${TMP_DIR}/${ARCHIVE}")
set -- $SHA_OUT
ACTUAL_SHA=$(printf '%s' "${1:-}" | tr -d '\r\n' | tr 'A-F' 'a-f')

if [ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]; then
    printf 'error: SHA-256 checksum mismatch (refusing to install)\n' >&2
    printf '  expected: %s\n' "$EXPECTED_SHA" >&2
    printf '  actual:   %s\n' "$ACTUAL_SHA" >&2
    exit 1
fi
printf 'Verified SHA-256: %s\n' "$ACTUAL_SHA"

tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"
if [ ! -f "${TMP_DIR}/fylgia" ]; then
    printf 'error: archive did not contain expected binary "fylgia"\n' >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
cp "${TMP_DIR}/fylgia" "${INSTALL_PATH}.tmp"
chmod 755 "${INSTALL_PATH}.tmp"
mv -f "${INSTALL_PATH}.tmp" "$INSTALL_PATH"

printf '\nInstalled fylgia %s to %s\n' "$TAG" "$INSTALL_PATH"

case ":${PATH:-}:" in
    *":${INSTALL_DIR}:"*)
        ;;
    *)
        printf '\nwarning: %s is not in your PATH.\n' "$INSTALL_DIR"
        printf 'Add it to your shell profile:\n'
        printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
        ;;
esac

printf '\nNext:\n'
printf '  fylgia up && fylgia wire\n'
