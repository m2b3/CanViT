#!/usr/bin/env bash
# Build poster-native figures via paper/exporter, compile the NeurIPS 2026
# poster variants (verifying 1 page each), and render PNG previews.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$REPO_ROOT/poster/dist"
mkdir -p "$DIST_DIR"

echo "=== Generating poster-native figures from paper/exports/*.json ==="
(cd "$REPO_ROOT" && uv run --project paper/exporter python poster/make_figures.py)

VARIANTS=(
  "editorial_light"
  "open_swiss"
)

if [ "$#" -gt 0 ]; then
  VARIANTS=("$@")
fi

echo "=== Compiling NeurIPS 2026 poster variants ==="
for v in "${VARIANTS[@]}"; do
  src="$REPO_ROOT/poster/variants/${v}.typ"
  pdf="$DIST_DIR/canvit_neurips2026_${v}.pdf"
  png="$DIST_DIR/canvit_neurips2026_${v}"
  echo "  -> ${v}"
  typst compile --root "$REPO_ROOT" "$src" "$pdf"
  pages=$(pdfinfo "$pdf" | awk '/^Pages:/ {print $2}')
  if [ "$pages" != "1" ]; then
    echo "ERROR: ${v} compiled to ${pages} pages (expected 1)!" >&2
    exit 1
  fi
  pdftoppm -png -r 75 -singlefile "$pdf" "$png"
done

echo "✓ All variants built cleanly (1 page each) in $DIST_DIR"
