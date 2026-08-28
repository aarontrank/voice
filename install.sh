#!/usr/bin/env bash
#
# Installs voice_analyzer (§12).
#
# Personal-use scope (D2) makes this simple: build from source, symlink onto
# PATH. No release archives, no checksums, no cross-compilation.
set -euo pipefail

PREFIX="${HOME}/.local"
INSTALL_SKILL=1
PROFILE_BUILD=1
LINK_MODE="symlink"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<EOF
usage: ./install.sh [options]

  --prefix DIR   install into DIR/bin (default: ${HOME}/.local)
  --copy         copy the binary instead of symlinking it
  --debug        build in debug mode (much slower at runtime; for development)
  --no-skill     do not install the Claude Code skill
  -h, --help     show this message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)   PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
    --copy)     LINK_MODE="copy"; shift ;;
    --debug)    PROFILE_BUILD=0; shift ;;
    --no-skill) INSTALL_SKILL=0; shift ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

say() { printf '  %s\n' "$*"; }
step() { printf '\n== %s\n' "$*"; }

step "toolchain"
if ! command -v cargo >/dev/null 2>&1; then
  # Deliberately not installing a toolchain on the user's behalf: rustup writes
  # to the shell profile and lays down ~1.5 GB.
  cat >&2 <<'EOF'
  cargo was not found on PATH.

  Install Rust, then re-run this script:

      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
      source "$HOME/.cargo/env"

  If rustup is already installed, you probably just need the second line.
EOF
  exit 1
fi
say "$(cargo --version)"

step "generated assets"
# The tagger and background corpus are built from Universal Dependencies
# treebanks. Those are not redistributable in derived form (GUM is CC BY-NC-SA),
# so they are generated here, once, for local use rather than shipped.
NEED_ASSETS=0
[ -s "${REPO}/assets/tagger.bin" ] || NEED_ASSETS=1
for f in background_stats.json background_impostors.bin background_phrases.bin; do
  [ -s "${REPO}/assets/${f}" ] || NEED_ASSETS=1
done

if [ "$NEED_ASSETS" -eq 0 ]; then
  say "already present"
else
  say "not present — generating them now (one time, a few minutes)"
  say "downloading Universal Dependencies treebanks (~44 MB)"
  "${REPO}/scripts/fetch-corpora.sh" treebanks

  # Staged deliberately: each generator is built without the asset it produces,
  # which is why the tools set default-features = false.
  say "training the part-of-speech tagger"
  ( cd "$REPO" && cargo run --release --quiet -p train-tagger -- --iters 10 >/dev/null )
  [ -s "${REPO}/assets/tagger.bin" ] || { echo "  tagger training produced nothing" >&2; exit 1; }
  say "tagger: $(du -h "${REPO}/assets/tagger.bin" | cut -f1)"

  say "building the background corpus"
  ( cd "$REPO" && cargo run --release --quiet -p build-background -- data/treebanks assets >/dev/null )
  [ -s "${REPO}/assets/background_stats.json" ] || { echo "  background build produced nothing" >&2; exit 1; }
  say "background: $(du -ch "${REPO}"/assets/background_* | tail -1 | cut -f1)"

  say "see data/treebanks/ATTRIBUTION.txt for the source licenses"
fi

step "build"
if [ "$PROFILE_BUILD" -eq 1 ]; then
  # Debug builds are 10-30x slower on this kind of numeric code, which turns a
  # corpus ingest from seconds into minutes.
  ( cd "$REPO" && cargo build --release --quiet -p voice_analyzer_cli )
  BIN="${REPO}/target/release/voice_analyzer"
else
  ( cd "$REPO" && cargo build --quiet -p voice_analyzer_cli )
  BIN="${REPO}/target/debug/voice_analyzer"
  say "debug build: expect it to be markedly slower"
fi
[ -x "$BIN" ] || { echo "build produced no binary at $BIN" >&2; exit 1; }
say "built $(du -h "$BIN" | cut -f1) binary"

step "install"
mkdir -p "${PREFIX}/bin"
DEST="${PREFIX}/bin/voice_analyzer"
rm -f "$DEST"
if [ "$LINK_MODE" = "symlink" ]; then
  ln -s "$BIN" "$DEST"
  say "symlinked $DEST -> $BIN"
  say "a later 'cargo build --release' takes effect with no reinstall"
else
  cp "$BIN" "$DEST"
  say "copied to $DEST"
fi

step "PATH"
case ":${PATH}:" in
  *":${PREFIX}/bin:"*)
    say "${PREFIX}/bin is already on PATH"
    ;;
  *)
    LINE="export PATH=\"${PREFIX}/bin:\$PATH\""
    SHELL_RC="${HOME}/.zshrc"
    [ -n "${BASH_VERSION:-}" ] && [ -f "${HOME}/.bashrc" ] && SHELL_RC="${HOME}/.bashrc"
    say "${PREFIX}/bin is NOT on your PATH. Add this line to ${SHELL_RC}:"
    printf '\n      %s\n\n' "$LINE"
    # Never edit a dotfile without being asked.
    if [ -t 0 ]; then
      printf '  append it now? [y/N] '
      read -r reply
      case "$reply" in
        [yY]*)
          printf '\n%s\n' "$LINE" >> "$SHELL_RC"
          say "appended. run: source ${SHELL_RC}"
          ;;
        *) say "left ${SHELL_RC} alone" ;;
      esac
    fi
    ;;
esac

step "data directory"
DATA="${VOICE_ANALYZER_HOME:-${HOME}/.voice_analyzer}"
mkdir -p "$DATA"
chmod 700 "$DATA"
if [ ! -f "${DATA}/config.toml" ]; then
  cat > "${DATA}/config.toml" <<'EOF'
# voice_analyzer configuration.
# Everything here is local. The tool makes no network requests.

[defaults]
profile = "default"
chunk_words = 400

[background]
# The shipped corpus is a bootstrap (580 documents). Build your own from real
# modern prose for better-grounded scores:
#   voice_analyzer --build-background ~/reading/
EOF
  say "wrote ${DATA}/config.toml"
else
  say "kept existing ${DATA}/config.toml"
fi
say "archive lives here and is never touched by uninstall"

if [ "$INSTALL_SKILL" -eq 1 ] && [ -d "${REPO}/skill" ]; then
  step "Claude Code skill"
  SKILL_DIR="${HOME}/.claude/skills/voice-analyzer"
  mkdir -p "$SKILL_DIR"
  cp -R "${REPO}/skill/." "$SKILL_DIR/"
  say "installed to $SKILL_DIR"
fi

step "self-test"
if "$DEST" --self-test; then
  :
else
  echo >&2
  echo "  self-test failed — the install is present but the build is not trustworthy." >&2
  exit 1
fi

step "done"
say "binary   $DEST"
say "archive  $DATA"
say "remove   ./uninstall.sh   (or: voice_analyzer --uninstall)"
printf '\n  Start with:\n    voice_analyzer --create me\n    voice_analyzer -p me -i ~/writing --recursive --tag essay\n\n'
