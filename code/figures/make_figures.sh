#!/usr/bin/env bash
# All figures of the paper, written to figures/ (PDF, plus PNG previews).
#   figuras_artigo.py   Figs. 1-7 (proposed system and synchronization)
#   esquema.tex         Fig. 8 (block diagram, TikZ standalone -> scheme.pdf)
#   ../jamming/figuras.py  Figs. 9-12 (application under jamming)
# Requires LaTeX with the newtx fonts, dvipng and ghostscript (matplotlib uses usetex).
# Usage: ./make_figures.sh
source "$(dirname "$0")/../common.sh"
FIG=$ROOT/figures
mkdir -p "$FIG"
cd "$ROOT/code/figures"
"$PY" figuras_artigo.py
"$PY" ../jamming/figuras.py
TMP=$(mktemp -d)
pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$TMP" esquema.tex > /dev/null
cp "$TMP/esquema.pdf" "$FIG/scheme.pdf"
rm -rf "$TMP"
echo "ok scheme"
echo "figures: done"
