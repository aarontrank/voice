#!/usr/bin/env bash
#
# Downloads the corpora the generators need. Nothing here is redistributed:
# each is fetched from its own project, under its own license.
#
#   data/treebanks   Universal Dependencies English EWT + GUM
#                    EWT: CC BY-SA 4.0 · GUM: CC BY-NC-SA 4.0
#                    Used by tools/train-tagger and tools/build-background.
#
#   data/validation  Public-domain novels from Project Gutenberg (optional)
#   data/valbg       A period-matched background for the D4 comparison (optional)
#                    Both used only by tools/validate.
set -euo pipefail

WHAT="${1:-treebanks}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

get() { # url, dest
  [ -s "$2" ] && { echo "  have $(basename "$2")"; return; }
  mkdir -p "$(dirname "$2")"
  if curl -sS -m 180 -f -o "$2" "$1"; then
    echo "  got  $(basename "$2")"
  else
    rm -f "$2"; echo "  MISS $(basename "$2") — $1" >&2; return 1
  fi
}

if [ "$WHAT" = "treebanks" ] || [ "$WHAT" = "all" ]; then
  echo "Universal Dependencies treebanks (~44 MB)"
  for split in train dev test; do
    get "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/master/en_ewt-ud-$split.conllu" \
        "data/treebanks/ewt/en_ewt-ud-$split.conllu"
    get "https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/master/en_gum-ud-$split.conllu" \
        "data/treebanks/gum/en_gum-ud-$split.conllu"
  done
  cat > data/treebanks/ATTRIBUTION.txt <<'ATTR'
These treebanks are not part of this repository. They were downloaded from the
Universal Dependencies project and remain under their own licenses:

  UD_English-EWT  — CC BY-SA 4.0
                    https://github.com/UniversalDependencies/UD_English-EWT
  UD_English-GUM  — CC BY-NC-SA 4.0  (NonCommercial)
                    https://github.com/UniversalDependencies/UD_English-GUM

Anything derived from them locally — the tagger weights and background corpus in
assets/ — inherits those terms. In particular GUM's NonCommercial clause applies,
which is why those artifacts are generated here rather than shipped.

If you cite this work, cite the Universal Dependencies project and the treebanks.
ATTR
  echo "  wrote data/treebanks/ATTRIBUTION.txt"
fi

if [ "$WHAT" = "validation" ] || [ "$WHAT" = "all" ]; then
  echo "Validation corpus — public-domain novels (~12 MB)"
  while read -r id author title; do
    get "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" "data/validation/${author}__${title}.txt" || true
  done <<'BOOKS'
1342 austen pride
161 austen sense
1400 dickens expectations
98 dickens twocities
76 twain huckfinn
74 twain tomsawyer
1661 doyle sherlock
2852 doyle hound
174 wilde dorian
921 wilde deprofundis
2701 melville mobydick
15859 melville redburn
BOOKS
  echo "Period-matched background — authors never tested (~5 MB)"
  while read -r id author title; do
    get "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" "data/valbg/${author}__${title}.txt" || true
  done <<'BG'
1260 bronte janeeyre
43 stevenson jekyll
110 hardy tess
145 eliot middlemarch
2148 poe tales
11 carroll alice
BG
fi

echo "done."
