# NeurIPS 2026 Poster

Landscape conference poster (`136 × 88 cm`, `53.5 × 34.6 in`) for **CanViT (Canvas Vision Transformer): Toward Active-Vision Foundation Models** (arXiv:2603.22570), sized within the NeurIPS `140 × 90 cm` board limit and compatible with a 36-inch plotter roll.

## Variants

- `editorial_light`: borderless three-column layout on a pure white ground with inline accent section rules (`poster/variants/editorial_light.typ`).
- `open_swiss`: three-column layout on a warm alabaster ground (`#faf9f6`) with vertical column hairlines, underlined headings, and white figure plates (`poster/variants/open_swiss.typ`).

## Building

Prerequisites: `uv`, `typst`, Poppler (`pdfinfo`, `pdfimages`, `pdftoppm`), and the Inter font family.

From the repository root:

```bash
./poster/build.sh                    # build figures and both variants
./poster/build.sh editorial_light    # build a single variant
```

Outputs are written to `poster/dist/` (gitignored):

- `poster/dist/canvit_neurips2026_<variant>.pdf`: print-ready single-page PDF with embedded fonts.
- `poster/dist/canvit_neurips2026_<variant>.png`: raster preview.
- `poster/dist/figures/`: poster-scaled vector plots (`1A–1B`, `3B–3C`, `4A–4D`, `5A–5C`) and extracted rollout and Canvas Attention PCA images.

## Data and figure provenance

Every reported number and plot reads from the paper pipeline rather than hand-copied values:

- `poster/data.typ` reads benchmark statistics, training budgets, and hardware metadata from `paper/latex/data_macros.json` and `paper/exports/*.json`, and policy colors from `poster/dist/figures/style_meta.json`.
- `poster/make_figures.py` imports drawing primitives and policy styles from `paper/exporter` (`canvit_paper_exporter`) to render poster-scaled figures (`3B–3C`, `4A–4D`, `5A–5C`) at a uniform `2.50×` print scale and export `style_meta.json` without altering `paper/exports/`.
- `poster/canvit_overview_1ab.typ` renders Figure `1A–1B` natively in Typst by reusing `paper/exporter/diagrams/canvit_overview_content.typ` with the lossless rollout images extracted from `paper/exports/canvit_overview.pdf`.
- `poster/canvas_attention_panelA.typ` renders the Canvas Attention Read-Write diagram (`3A`) natively in Typst at column width using PCA PNGs extracted from `paper/exports/canvas_attention_combined.pdf`.
- `arch_overview.pdf` (`2`) is embedded directly from `paper/exports/`; citations read from `paper/latex/references.bib` via `poster/compact_biblio_style.csl`; the NeurIPS logo, badge icons, and QR codes read from `site/assets/`.
