# NeurIPS 2026 Poster

Landscape conference poster (`136 × 88 cm`, `53.5 × 34.6 in`) for **CanViT (Canvas Vision Transformer): Toward Active-Vision Foundation Models** (arXiv:2603.22570), sized within the NeurIPS `140 × 90 cm` board limit and compatible with a 36-inch plotter roll.

## Building

Prerequisites: `uv`, `typst`, Poppler (`pdfinfo`, `pdfimages`, `pdftoppm`), and the Inter font family.

From the repository root:

```bash
./poster/build.sh
```

Outputs are written to `poster/dist/` (gitignored):

- `poster/dist/canvit_neurips2026_poster.pdf`: print-ready single-page PDF with embedded fonts.
- `poster/dist/canvit_neurips2026_poster.png`: raster preview and NeurIPS web upload PNG (`4451 × 2880`, within the `5120 × 2880` / `10 MB` limit).
- `poster/dist/canvit_neurips2026_thumb.png`: NeurIPS web thumbnail (`320 × 256`) rendered from `site/assets/logos/canvit-wordmark.svg`.
- `poster/dist/figures/`: poster-scaled vector plots (`1A–1B`, `3B–3C`, `4A–4D`, `5A–5C`), extracted rollout and Canvas Attention PCA images, and `canvit_overview/coords.json`.

## Data and figure provenance

CanViT results, compute budgets, policy colors, and plots read from the paper pipeline (with published ImageNet-1k baseline numbers from cited papers kept alongside Table 1 bindings in `poster/data.typ`):

- `poster/data.typ` reads benchmark statistics, training budgets, hardware metadata, and policy colors from `paper/latex/data_macros.json` and `paper/exports/*.json`.
- `poster/make_figures.py` imports drawing primitives from `paper/exporter` (`canvit_paper_exporter`) to render poster-scaled figures (`3B–3C`, `4A–4D`, `5A–5C`) at a uniform `2.50×` print scale without altering `paper/exports/`.
- `poster/canvit_overview_1ab.typ` renders Figure `1A–1B` natively in Typst by reusing `paper/exporter/diagrams/canvit_overview_content.typ` with the lossless rollout images extracted from `paper/exports/canvit_overview.pdf`.
- `poster/canvas_attention_panelA.typ` renders the Canvas Attention Read-Write diagram (`3A`) natively in Typst at column width using PCA PNGs extracted from `paper/exports/canvas_attention_combined.pdf`.
- `arch_overview.pdf` (`2`) is embedded directly from `paper/exports/`; citations read from `paper/latex/references.bib` via `poster/compact_biblio_style.csl`; the NeurIPS logo, badge icons, and QR codes read from `site/assets/`.
