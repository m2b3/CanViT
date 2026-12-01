#!/usr/bin/env bash
# Build poster-native figures via paper/exporter, compile the NeurIPS 2026
# poster (verifying 1 page), and export the NeurIPS web PNG and 320×256 thumbnail.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$REPO_ROOT/poster/dist"
mkdir -p "$DIST_DIR"

echo "=== Generating poster-native figures from paper/exports/*.json ==="
(cd "$REPO_ROOT" && uv run --project paper/exporter python poster/make_figures.py)

src="$REPO_ROOT/poster/poster.typ"
pdf="$DIST_DIR/canvit_neurips2026_poster.pdf"
png="$DIST_DIR/canvit_neurips2026_poster"
thumb="$DIST_DIR/canvit_neurips2026_thumb.png"

echo "=== Compiling NeurIPS 2026 poster ==="
typst compile --root "$REPO_ROOT" "$src" "$pdf"
pages=$(pdfinfo "$pdf" | awk '/^Pages:/ {print $2}')
if [ "$pages" != "1" ]; then
  echo "ERROR: poster compiled to ${pages} pages (expected 1)!" >&2
  exit 1
fi

# NeurIPS web upload limits: poster <= 5120×2880 (<= 10 MB), thumbnail 320×256 (<= 5 MB).
pdftoppm -png -scale-to-y 2880 -scale-to-x -1 -singlefile "$pdf" "$png"
typst compile --root "$REPO_ROOT" --ppi 72 - "$thumb" <<'TYP'
#set page(width: 320pt, height: 256pt, margin: 28pt, fill: white)
#align(center + horizon, image("/site/assets/logos/canvit-wordmark.svg", width: 100%))
TYP

echo "✓ Built cleanly (1 page) in $DIST_DIR"
