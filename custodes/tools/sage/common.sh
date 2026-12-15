# Shared paths and pins for tools/sage/*.sh. Sourced, not executed.
# micromamba is pinned by version AND by a sha256 recorded here in the repo. The release also
# publishes a sidecar micromamba-linux-64.sha256, but it is served from the same place as the
# binary, so it is checked as a second opinion only; the pin below is the authority.
MM_VERSION="2.10.0-0"
MM_URL="https://github.com/mamba-org/micromamba-releases/releases/download/${MM_VERSION}/micromamba-linux-64"
MM_SHA256="701f39c06f8e6a670a0e186c8479b9e5c0502a2f0cda6cef65d83bdd2875e8bd"
CUSTODIET_HOME="${CUSTODIET_HOME:-$HOME/.local/share/custodiet}"
MM_DIR="$CUSTODIET_HOME/micromamba"
MM_BIN="$MM_DIR/bin/micromamba"
MM_ROOT="$MM_DIR/root"
SAGE_ENV="$CUSTODIET_HOME/sage-env"
SAGE_TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAGE_LOCK="$SAGE_TOOLS_DIR/sage-linux-64.lock"
SAGE_SPEC=("sage=10.10" "python=3.13")

die() { echo "tools/sage: $*" >&2; exit 1; }

# Download micromamba if absent; verify the pinned sha256 every time (fail closed).
ensure_micromamba() {
  mkdir -p "$MM_DIR/bin"
  if [ ! -x "$MM_BIN" ]; then
    local tmp="$MM_BIN.part" t0
    t0=$(date +%s)
    curl -fsSL --retry 3 -o "$tmp" "$MM_URL" || die "download of micromamba failed"
    echo "micromamba download: $(stat -c %s "$tmp") bytes in $(( $(date +%s) - t0 )) s"
    local side
    side=$(curl -fsSL "$MM_URL.sha256" 2>/dev/null | tr -d '[:space:]' || true)
    if [ -n "$side" ] && [ "$side" != "$MM_SHA256" ]; then
      rm -f "$tmp"; die "sidecar sha256 $side disagrees with the pinned $MM_SHA256"
    fi
    chmod +x "$tmp"; mv "$tmp" "$MM_BIN"
  fi
  local got
  got=$(sha256sum "$MM_BIN" | cut -d' ' -f1)
  if [ "$got" != "$MM_SHA256" ]; then
    rm -f "$MM_BIN"
    die "micromamba sha256 mismatch: got $got, pinned $MM_SHA256 (binary removed)"
  fi
}

# Run micromamba with no user rc files and no inherited Python variables.
mm() {
  env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV MAMBA_ROOT_PREFIX="$MM_ROOT" \
    "$MM_BIN" --no-rc -r "$MM_ROOT" "$@"
}
