// CanViT NeurIPS 2026 landscape poster (136 × 88 cm, inside 140 × 90 cm).

#import "/poster/theme.typ": *

#set page(
  width: poster-width,
  height: poster-height,
  margin: (x: 1.25cm, top: 0.85cm, bottom: 0.85cm),
  fill: white,
)

#set text(font: "Inter", size: 24pt, fill: c-body, lang: "en")
#set par(leading: 0.56em, justify: false)
#set block(spacing: 0pt)

#grid(
  columns: (1fr,),
  rows: (auto, 1fr, auto),
  row-gutter: 0.65cm,

  poster-header(),

  grid(
    columns: (poster-col-w, poster-col-w, poster-col-w),
    column-gutter: poster-gutter,

    // Column 1: Introduction (1A, 1B) -> Architecture (2)
    grid(
      columns: (1fr,),
      rows: (auto, 1fr),
      row-gutter: 3.15cm,

      sec("Introduction", gap-after: 0.50cm, {
        intro-bullets()
        v(0.76cm)
        image("/poster/dist/figures/canvit_overview_1ab.pdf", width: 100%)
      }),

      sec("Architecture", gap-after: 0.50cm, {
        arch-lead()
        v(0.68cm)
        arch-figure()
      }),
    ),

    // Column 2: Canvas Attention (3A–3C) -> Pretraining -> Comparison
    grid(
      columns: (1fr,),
      rows: (auto, auto, 1fr),
      row-gutter: 1.98cm,

      sec("Canvas Attention", gap-after: 0.48cm, {
        canvas-attn-lead()
        v(0.36cm)
        canvas-attention-stacked()
      }),

      sec("Pretraining: Passive-to-Active Dense Latent Distillation", gap-after: 0.48cm, {
        pretraining-diagram()
      }),

      sec("Comparison with Prior Work", gap-after: 0.56cm, {
        sota-table()
      }),
    ),

    // Column 3: Main Results (4A–4D) -> Effects of Canvas Resolution (5A–5C) -> Conclusion
    grid(
      columns: (1fr,),
      rows: (auto, auto, 1fr),
      row-gutter: 1.38cm,

      sec("Main Results", gap-after: 0.46cm, {
        image("/poster/dist/figures/main_results_2x2.pdf", width: 100%)
        v(0.38cm)
        results-takeaways()
      }),

      sec("Effects of Canvas Resolution", gap-after: 0.46cm, {
        image("/poster/dist/figures/resolution_1x3.pdf", width: 100%)
        v(0.36cm)
        canvas-res-takeaways()
      }),

      sec("Conclusion", gap-after: 0.48cm, {
        conclusion-and-qrs()
      }),
    ),
  ),

  poster-footer(),
)
