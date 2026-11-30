// Variant: Open Swiss — warm alabaster ground (#faf9f6), column hairlines,
// underlined headings, and white figure plates.

#import "/poster/theme.typ": *

#set page(
  width: poster-width,
  height: poster-height,
  margin: (x: 1.25cm, top: 0.85cm, bottom: 0.85cm),
  fill: c-paper,
)

#set text(font: "Inter", size: 24pt, fill: c-body, lang: "en")
#set par(leading: 0.56em, justify: false)
#set block(spacing: 0pt)

#let fig-plate(body) = block(width: 100%, fill: white, radius: 4pt, inset: 0.22cm, body)
#let col-hairline = align(center, line(start: (0pt, 0pt), end: (0pt, 72.75cm), stroke: 1.1pt + c-rule))

#grid(
  columns: (1fr,),
  rows: (auto, 1fr, auto),
  row-gutter: 0.65cm,

  poster-header(),

  grid(
    columns: (poster-col-w, poster-gutter, poster-col-w, poster-gutter, poster-col-w),
    align: top,

    // Column 1: Introduction (1A, 1B) -> Architecture (2)
    grid(
      columns: (1fr,),
      rows: (auto, 1fr),
      row-gutter: 3.55cm,

      sec("Introduction", rule-below: true, gap-after: 0.64cm, {
        intro-bullets(font-size: 24.0pt)
        v(0.70cm)
        fig-plate(image("/poster/dist/figures/canvit_overview_1ab.pdf", width: 100%))
      }),

      sec("Architecture", rule-below: true, gap-after: 0.68cm, {
        arch-lead(font-size: 24.0pt)
        v(0.66cm)
        fig-plate(arch-figure())
      }),
    ),

    col-hairline,

    // Column 2: Canvas Attention (3A–3C) -> Pretraining -> Comparison
    grid(
      columns: (1fr,),
      rows: (auto, auto, 1fr),
      row-gutter: 1.98cm,

      sec("Canvas Attention", rule-below: true, gap-after: 0.72cm, {
        canvas-attn-lead()
        v(0.36cm)
        fig-plate(canvas-attention-stacked(x-span: 30.7cm, y-step: 2.04cm))
      }),

      sec("Pretraining: Passive-to-Active Dense Latent Distillation", rule-below: true, gap-after: 0.58cm, {
        pretraining-diagram(
          box-font: 21.4pt,
          sub-font: 18.0pt,
          loss-size: 26.8pt,
          note-size: 20.6pt,
          row-gap: 2.40cm,
          label-bg: c-paper,
        )
      }),

      sec("Comparison with Prior Work", rule-below: true, gap-after: 0.64cm, {
        sota-table(font-size: 23.2pt, note-size: 18.8pt)
      }),
    ),

    col-hairline,

    // Column 3: Results (4A–4D) -> Effects of Canvas Resolution (5A–5C) -> Conclusion
    grid(
      columns: (1fr,),
      rows: (auto, auto, 1fr),
      row-gutter: 1.02cm,

      sec("Results", rule-below: true, gap-after: 0.54cm, {
        fig-plate(image("/poster/dist/figures/main_results_2x2.pdf", width: 100%))
        v(0.34cm)
        results-takeaways(font-size: 22.0pt, item-gap: 0.76em)
      }),

      sec("Effects of Canvas Resolution", rule-below: true, gap-after: 0.54cm, {
        fig-plate(image("/poster/dist/figures/resolution_1x3.pdf", width: 100%))
        v(0.32cm)
        canvas-res-takeaways(font-size: 21.8pt, item-gap: 0.68em)
      }),

      sec("Conclusion", rule-below: true, gap-after: 0.62cm, {
        conclusion-and-qrs(qr-size: 6.10cm, font-size: 21.4pt, leading: 0.45em)
      }),
    ),
  ),

  poster-footer(),
)
