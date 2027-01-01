#!/usr/bin/env sh
set -eu

REPO="WuP1ao0/siftrun"
RELEASES_URL="https://github.com/${REPO}/releases"
API_LATEST_URL="https://api.github.com/repos/${REPO}/releases/latest"

VERSION="${SIFTRUN_VERSION:-}"
DRY_RUN="${SIFTRUN_DRY_RUN:-0}"
NO_RULES="${SIFTRUN_NO_RULES:-0}"
ONLY="${SIFTRUN_ONLY:-}"
AUDITOR_DIR="${SIFTRUN_AUDITOR_DIR:-}"
INSTALL_DIR="${SIFTRUN_INSTALL_DIR:-}"

usage() {
  cat <<'EOF'
Install siftrun-mcp from GitHub Releases.

Usage:
  curl -fsSL https://raw.githubusercontent.com/WuP1ao0/siftrun/main/scripts/install.sh | sh
  sh scripts/install.sh [OPTIONS]

Options:
  --version <tag>       Release tag to install (default: latest)
  --dry-run             Preview client configuration changes without writing
  --no-rules            Skip writing siftrun usage rules into client rule files
  --only <clients>      Comma-separated client IDs to configure
  --auditor-dir <path>  Enable the ManuSift auditor with this directory
  --install-dir <dir>   Binary install directory (default: $HOME/.local/bin)
  --help                Show this help text

Environment variables:
  SIFTRUN_VERSION, SIFTRUN_DRY_RUN, SIFTRUN_NO_RULES, SIFTRUN_ONLY,
  SIFTRUN_AUDITOR_DIR, SIFTRUN_INSTALL_DIR

Supported platforms:
  Linux x86_64, macOS arm64
EOF
}

die() {
  printf 'install.sh: %s\n' "$1" >&2
  exit 1
}

normalize_bool() {
  lower="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    1|true|yes|on) printf '1' ;;
    *) printf '0' ;;
  esac
}

validate_version() {
  case "$1" in
    ""|*..*|-*) return 1 ;;
  esac
  printf '%s\n' "$1" | grep -Eq '^v?[A-Za-z0-9._-]+$'
}

fetch_file() {
  url="$1"
  dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL -H "User-Agent: siftrun-installer" "$url" -o "$dest"
  elif command -v wget >/dev/null 2>&1; then
    wget -q -O "$dest" --header="User-Agent: siftrun-installer" "$url"
  else
    die "curl or wget is required to download release files"
  fi
}

verify_checksum() {
  file="$1"
  sums="$2"
  asset="$3"
  if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL="$(sha256sum "$file" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    ACTUAL="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    die "sha256sum or shasum is required to verify downloads"
  fi
  EXPECTED="$(tr -d '\r' < "$sums" | awk -v asset="$asset" '{ name=$2; sub(/^\*/, "", name); if (name == asset) { print $1; exit } }')"
  if [ -z "$EXPECTED" ]; then
    die "missing checksum entry for ${asset} in SHA256SUMS.txt"
  fi
  ACTUAL="$(printf '%s' "$ACTUAL" | tr '[:upper:]' '[:lower:]')"
  EXPECTED="$(printf '%s' "$EXPECTED" | tr '[:upper:]' '[:lower:]')"
  if [ "$ACTUAL" != "$EXPECTED" ]; then
    die "SHA-256 mismatch for ${asset}: expected ${EXPECTED}, got ${ACTUAL}"
  fi
  printf 'Verified SHA-256 for %s\n' "$asset"
}

run_install() {
  bin="$1"
  if [ "$DRY_RUN" = "1" ]; then
    set -- install --dry-run --install-dir "$INSTALL_DIR"
  else
    set -- install --no-copy --install-dir "$INSTALL_DIR"
  fi
  if [ "$NO_RULES" != "1" ]; then
    set -- "$@" --with-rules
  fi
  if [ -n "$ONLY" ]; then
    set -- "$@" --only "$ONLY"
  fi
  if [ -n "$AUDITOR_DIR" ]; then
    set -- "$@" --auditor-kind manusift --auditor-dir "$AUDITOR_DIR"
  fi
  "$bin" "$@"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires a value"
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --no-rules)
      NO_RULES=1
      shift
      ;;
    --only)
      [ "$#" -ge 2 ] || die "--only requires a value"
      ONLY="$2"
      shift 2
      ;;
    --only=*)
      ONLY="${1#*=}"
      shift
      ;;
    --auditor-dir)
      [ "$#" -ge 2 ] || die "--auditor-dir requires a value"
      AUDITOR_DIR="$2"
      shift 2
      ;;
    --auditor-dir=*)
      AUDITOR_DIR="${1#*=}"
      shift
      ;;
    --install-dir)
      [ "$#" -ge 2 ] || die "--install-dir requires a value"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --install-dir=*)
      INSTALL_DIR="${1#*=}"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (use --help for usage)"
      ;;
  esac
done

DRY_RUN="$(normalize_bool "$DRY_RUN")"
NO_RULES="$(normalize_bool "$NO_RULES")"

if [ -z "$INSTALL_DIR" ]; then
  INSTALL_DIR="$HOME/.local/bin"
fi

if [ -n "$VERSION" ] && ! validate_version "$VERSION"; then
  die "invalid release tag: $VERSION"
fi

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
case "${OS_NAME}:${ARCH_NAME}" in
  Linux:x86_64|Linux:amd64)
    ASSET="siftrun-mcp-linux-x86_64"
    ;;
  Darwin:arm64|Darwin:aarch64)
    ASSET="siftrun-mcp-macos-arm64"
    ;;
  *)
    die "unsupported platform ${OS_NAME}/${ARCH_NAME}; build from source with: cargo build --release -p siftrun-mcp"
    ;;
esac

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

if [ -z "$VERSION" ]; then
  LATEST_JSON="$TMP_DIR/latest-release.json"
  fetch_file "$API_LATEST_URL" "$LATEST_JSON"
  VERSION="$(tr -d '\r' < "$LATEST_JSON" | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  if [ -z "$VERSION" ]; then
    die "failed to resolve the latest release tag from GitHub API"
  fi
fi

if ! validate_version "$VERSION"; then
  die "invalid release tag: $VERSION"
fi

BASE_URL="${RELEASES_URL}/download/${VERSION}"
TMP_BIN="$TMP_DIR/$ASSET"
TMP_SUMS="$TMP_DIR/SHA256SUMS.txt"

printf 'Downloading siftrun %s for %s\n' "$VERSION" "$ASSET"
fetch_file "${BASE_URL}/${ASSET}" "$TMP_BIN"
fetch_file "${BASE_URL}/SHA256SUMS.txt" "$TMP_SUMS"

verify_checksum "$TMP_BIN" "$TMP_SUMS" "$ASSET"

if [ "$DRY_RUN" = "1" ]; then
  chmod 0755 "$TMP_BIN"
  run_install "$TMP_BIN"
  printf 'Dry run complete. No files were written to %s\n' "$INSTALL_DIR"
else
  mkdir -p "$INSTALL_DIR"
  DEST="$INSTALL_DIR/siftrun-mcp"
  cp "$TMP_BIN" "$DEST"
  chmod 0755 "$DEST"
  run_install "$DEST"
  printf 'Installed siftrun-mcp to %s\n' "$DEST"
fi
