#!/usr/bin/env bash
#
# Removes voice_analyzer (§12). Leaves your archive alone unless --purge.
set -euo pipefail

PREFIX="${HOME}/.local"
PURGE=0
ASSUME_YES=0

usage() {
  cat <<EOF
usage: ./uninstall.sh [options]

  --prefix DIR   where it was installed (default: ${HOME}/.local)
  --purge        ALSO delete your archived writing and background corpus
  --yes          do not prompt for confirmation
  -h, --help     show this message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="${2:?--prefix needs a directory}"; shift 2 ;;
    --purge)  PURGE=1; shift ;;
    --yes)    ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

say() { printf '  %s\n' "$*"; }

DEST="${PREFIX}/bin/voice_analyzer"
SKILL_DIR="${HOME}/.claude/skills/voice-analyzer"
DATA="${VOICE_ANALYZER_HOME:-${HOME}/.voice_analyzer}"

printf '\n== removing\n'
if [ -e "$DEST" ] || [ -L "$DEST" ]; then
  rm -f "$DEST"; say "removed $DEST"
else
  say "no binary at $DEST"
fi
if [ -d "$SKILL_DIR" ]; then
  rm -rf "$SKILL_DIR"; say "removed $SKILL_DIR"
else
  say "no skill at $SKILL_DIR"
fi

# The PATH line, if this installer added one.
for RC in "${HOME}/.zshrc" "${HOME}/.bashrc"; do
  if [ -f "$RC" ] && grep -qF "${PREFIX}/bin:\$PATH" "$RC" 2>/dev/null; then
    say "note: ${RC} still adds ${PREFIX}/bin to PATH; remove that line if nothing else needs it"
  fi
done

printf '\n== your data\n'
if [ ! -d "$DATA" ]; then
  say "no archive at $DATA"
  exit 0
fi

# `set -euo pipefail` plus a `find` on a directory that may not exist is a silent
# exit: find returns non-zero, pipefail propagates it, and -e ends the script
# before it says anything. That made --purge quietly do nothing on an archive
# that had a config file but no profiles yet.
PROFILES=$( { find "${DATA}/profiles" -maxdepth 1 -mindepth 1 -type d 2>/dev/null || true; } | wc -l | tr -d ' ')
SIZE=$( { du -sh "$DATA" 2>/dev/null || true; } | cut -f1)
[ -n "$SIZE" ] || SIZE="unknown size"
say "$DATA — ${PROFILES} profile(s), ${SIZE}"

if [ "$PURGE" -ne 1 ]; then
  say "left in place. Use --purge to delete it."
  exit 0
fi

# Deleting an archive of someone's personal writing is not reversible and it is
# not reconstructible from anywhere else, so it takes a deliberate confirmation.
cat <<EOF

  --purge will permanently delete:
    - every archived document in every profile
    - the background corpus you built
  None of it can be rebuilt by this tool.

  Export anything you want to keep first:
    voice_analyzer --export <name>.vaprof --with-corpus
EOF

if [ "$ASSUME_YES" -ne 1 ]; then
  printf '\n  type the word DELETE to confirm: '
  read -r reply
  if [ "$reply" != "DELETE" ]; then
    say "aborted; nothing was deleted"
    exit 0
  fi
fi
rm -rf "$DATA"
say "deleted $DATA"
