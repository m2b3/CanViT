// Shared CanViT NeurIPS 2026 poster components (136 × 88 cm, inside 140 × 90 cm).
// Palette follows site/css/canvit.css: Glimpse Blue (#2d6cdf), Canvas Red (#e0483e),
// Policy Teal (#0d9488).

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import "data.typ": meta, stats, policy_colors, funding_text
#import "canvas_attention_panelA.typ": canvas-attention-panelA

#let poster-width = 136cm
#let poster-height = 88cm
#let poster-col-w = 43.0cm
#let poster-gutter = 2.25cm

#let c-glimpse = rgb("#2d6cdf")
#let c-glimpse-soft = rgb("#eff6ff")
#let c-glimpse-border = rgb("#93c5fd")
#let c-canvas = rgb("#e0483e")
#let c-policy = rgb("#0d9488")

#let c-ink = rgb("#0f172a")
#let c-body = rgb("#1e293b")
#let c-muted = rgb("#475569")
#let c-subtle = rgb("#64748b")
#let c-rule = rgb("#cbd5e1")
#let c-snow = rgb("#f8fafc")
#let c-paper = rgb("#faf9f6")

#let c-brand-grad = gradient.linear(c-canvas, c-glimpse, angle: 0deg)

#let t-glimpse(body) = text(fill: c-glimpse, weight: "bold", body)
#let t-canvas(body) = text(fill: c-canvas, weight: "bold", body)

// Inline legend bar matching \policyswatch in CanViT_Toward_AVFMs.tex and style.py.
#let pswatch(policy-key, label) = box[
  #box(baseline: -0.24em, rect(width: 0.88em, height: 3.6pt, radius: 1pt, fill: rgb(policy_colors.at(policy-key))))#h(0.24em)#label
]

#let title-lockup(title-size: 88pt, text-fill: c-ink) = {
  set text(size: title-size, weight: "extrabold", tracking: -0.028em, bottom-edge: "baseline")
  [#box(text(fill: c-brand-grad)[CanViT])#h(-0.04em)#text(fill: text-fill)[: #meta.subtitle]]
}

#let aff-sup(x, fill: c-muted) = text(size: 0.64em, baseline: -0.35em, weight: "semibold", fill: fill)[#x]

#let author-line(size: 34.5pt, fill: c-ink, sup-fill: c-muted) = {
  set text(size: size, fill: fill, weight: "semibold", bottom-edge: "descender")
  meta.authors.map(a => [#a.name#aff-sup(a.aff, fill: sup-fill)]).join(h(0.95em))
}

#let affiliation-line(size: 25pt, fill: c-muted, sup-fill: c-subtle) = {
  set text(size: size, fill: fill, weight: "regular", bottom-edge: "descender")
  meta.affiliations.map(a => [#aff-sup(a.num, fill: sup-fill)#a.name]).join(h(1.0em))
}

#let header-logos-row(scale: 1.24) = {
  let lamarck-lockup = grid(
    columns: (auto, auto),
    column-gutter: 0.22cm * scale,
    align: left + horizon,
    image("/poster/assets/logos/lamarck-labs.svg", height: 2.52cm * scale),
    {
      set par(leading: 0.36em)
      text(size: 24.0pt * scale, weight: "extrabold", fill: c-ink, tracking: -0.02em)[Lamarck\ Labs]
    },
  )

  let affiliations-group = grid(
    columns: (auto, auto, auto, auto, auto),
    column-gutter: 0.64cm * scale,
    align: center + horizon,
    lamarck-lockup,
    image("/poster/assets/logos/mcgill.svg", height: 2.48cm * scale),
    image("/poster/assets/logos/mila.svg", height: 2.38cm * scale),
    image("/poster/assets/logos/laval.svg", height: 2.86cm * scale),
    image("/poster/assets/logos/m2b3.png", height: 2.20cm * scale),
  )

  // Center "2026" beneath the NeurIPS wordmark (neurips.svg viewBox 59.67 × 26.74; wordmark rel_x = 0.30..1.00).
  let nh = 3.35cm * scale
  let nw = nh * (59.671822 / 26.738739)
  let neurips-venue = box(width: nw, height: nh, {
    image("/site/assets/logos/neurips.svg", width: nw, height: nh)
    place(
      bottom + left,
      dx: nw * 0.30,
      dy: -0.16cm * scale,
      box(
        width: nw * 0.70,
        align(center, text(size: 19.5pt * scale, weight: "bold", fill: rgb("#5b3e96"), tracking: 0.05em)[2026]),
      ),
    )
  })

  grid(
    columns: (auto, auto, auto),
    column-gutter: 1.05cm * scale,
    align: center + horizon,
    affiliations-group,
    line(start: (0pt, 0pt), end: (0pt, 3.35cm * scale), stroke: 1.6pt + c-rule),
    neurips-venue,
  )
}

#let poster-header(title-size: 88pt, logo-scale: 1.24) = {
  block(width: 100%, {
    grid(
      columns: (1fr, auto),
      column-gutter: 0.75cm,
      align: (left + horizon, right + horizon),
      stack(
        dir: ttb,
        spacing: 0pt,
        title-lockup(title-size: title-size, text-fill: c-ink),
        v(0.54cm),
        author-line(),
        v(0.30cm),
        affiliation-line(),
      ),
      header-logos-row(scale: logo-scale),
    )
    v(0.46cm)
    rect(width: 100%, height: 4.5pt, fill: c-brand-grad)
  })
}

#let sec(title, accent: c-ink, size: 36pt, rule-below: false, gap-after: 0.50cm, body) = {
  block(width: 100%, {
    if rule-below {
      block(below: 0pt, text(size: size, weight: "extrabold", fill: accent, tracking: -0.02em, bottom-edge: "descender", title))
      v(0.16cm)
      line(length: 100%, stroke: 2.6pt + c-rule.darken(14%))
    } else {
      grid(
        columns: (auto, 1fr),
        column-gutter: 0.45cm,
        align: (left + horizon, horizon),
        text(size: size, weight: "extrabold", fill: accent, tracking: -0.02em, bottom-edge: "descender", title),
        line(length: 100%, stroke: 2.4pt + c-rule.darken(10%)),
      )
    }
    v(gap-after)
    body
  })
}

#let intro-bullets(font-size: 24.2pt, leading: 0.50em, item-gap: 0.90em) = {
  set text(size: font-size, fill: c-body)
  set par(leading: leading)
  set list(spacing: item-gap, indent: 0.05em, body-indent: 0.42em)
  [
    - Inspired by human vision, *active computer vision* processes scenes via sequential, localized #t-glimpse[glimpses] #box[for efficient] perception, yet lags passive models, especially on dense prediction.
    - Active vision splits into an *observer* (instantaneous vision and memory) and a *policy* (action selection). Prior work often focused on policies, yet *no policy can make up for a poor observer*.
    - #box(text(fill: c-brand-grad, weight: "extrabold")[CanViT]) (#t-canvas[Canvas] #t-glimpse[Vision Transformer]) is a task- and policy-agnostic *Active-Vision Foundation Model (AVFM)*: #box[a general-purpose] observer pretrained without labels or reinforcement learning.
  ]
}

#let arch-lead(font-size: 24.2pt, leading: 0.52em) = {
  set text(size: font-size, fill: c-body)
  set par(leading: leading)
  [
    CanViT connects a retinotopic ViT #t-glimpse[glimpse] backbone and a spatiotopic #t-canvas[canvas] memory (*Fig.~2*) through interleaved Canvas Attention *Read (R)* and *Write (W)*, omitting canvas self-attention and MLPs.
  ]
}

#let arch-figure() = box(width: 100%, {
  place(top + left, dx: 0.04cm, dy: 0pt, text(size: 29pt, weight: "bold", fill: c-ink)[2])
  image("/paper/exports/arch_overview.pdf", width: 100%)
})

#let canvas-attn-lead(font-size: 21.8pt, leading: 0.46em) = {
  set text(size: font-size, fill: c-body)
  set par(leading: leading)
  [
    Asymmetric cross-attention (*Fig.~3A*) with *Scene-Relative RoPE (SR-RoPE)* omits canvas QKVO projections, scaling #box[sub-quadratically] (*Fig.~3B*) and cutting Read/Write pair cost for #{stats.rw_grid}² canvas patches from #stats.rw_full_gf to #box[#stats.rw_asym_gf GFLOPs (*Fig.~3C*).]
  ]
}

#let canvas-attention-stacked(x-span: 31.1cm, y-step: 2.06cm, gap: 0.40cm) = {
  canvas-attention-panelA(x-span: x-span, y-step: y-step)
  v(gap)
  image("/poster/dist/figures/canvas_attention_bc_1x2.pdf", width: 100%)
}

// Top row: non-recurrent single-pass teacher. Bottom row: recurrent CanViT-B student.
#let pretraining-diagram(
  box-font: 21.6pt,
  sub-font: 18.2pt,
  loss-size: 27.0pt,
  note-size: 20.8pt,
  node-w: (10.15cm, 12.85cm, 17.90cm),
  row-gap: 2.38cm,
  col-gap: 1.05cm,
  pad-y: 0.36cm,
  eq-gap: 0.42cm,
  label-bg: white,
) = {
  let nbox(title, sub, w, fill: c-snow, stroke: 1.7pt + c-rule, tfill: c-ink) = box(
    width: w,
    fill: fill,
    stroke: stroke,
    radius: 7pt,
    inset: (x: 0.3cm, y: pad-y),
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.26cm,
      text(size: box-font, weight: "extrabold", fill: tfill, title),
      text(size: sub-font, fill: c-muted, sub),
    )),
  )

  // Compensate for Fletcher node boxes extending above reported diagram bounds.
  v(0.20cm)
  align(center, diagram(
    spacing: (col-gap, row-gap),
    node-stroke: none,
    node-inset: 0pt,
    edge-stroke: 2.4pt + c-muted,

    node((0, 0), nbox("512² px scene", "ImageNet-21k", node-w.at(0)), name: <t-in>),
    node((1, 0), nbox([Frozen DINOv3 ViT-B#text(weight: "regular")[#cite(<simeoniDINOv32026>)]], "passive teacher, single pass", node-w.at(1)), name: <t-mod>),
    node((2, 0), nbox([$bold(Z)^* in RR^(H times W times D), bold(z)^* in RR^D$], "standardized dense and CLS targets", node-w.at(2)), name: <t-out>),

    node((0, 1), nbox("128² px glimpses", [1 F-IID + 1 R-IID, $p(s) prop 1 - s$], node-w.at(0), fill: c-glimpse-soft, stroke: 1.8pt + c-glimpse-border, tfill: c-glimpse), name: <s-in>),
    node((1, 1), nbox([#box(text(fill: c-brand-grad)[CanViT-B]) (32² #t-canvas[canvas])], "randomly initialized, no labels or RL", node-w.at(1), fill: c-snow, stroke: 1.9pt + c-ink.lighten(25%), tfill: c-ink), name: <s-mod>, outset: 2pt),
    node((2, 1), nbox([$hat(bold(Z))_t = W_C "LN"(#text(fill: c-canvas)[$bold(C)_t$]), hat(bold(z))_t = W_h "LN"(bold(h)_t)$], [linearly decoded #t-canvas[canvas] and CLS], node-w.at(2), fill: c-snow, stroke: 1.7pt + c-rule, tfill: c-ink), name: <s-out>),

    edge(<t-in>, <t-mod>, "->"),
    edge(<t-mod>, <t-out>, "->"),
    edge(<s-in>, <s-mod>, "->", stroke: 2.4pt + c-glimpse),
    edge(<s-mod>, <s-out>, "->", stroke: 2.4pt + c-muted),
    edge(
      <s-mod>,
      <s-mod>,
      "->",
      bend: -126deg,
      loop-angle: -90deg,
      mark-scale: 0.90,
      stroke: 2.4pt + c-body,
      label: text(size: sub-font - 1pt, weight: "bold", fill: c-body)[recurrent (#text(fill: c-canvas)[$bold(C)_t$], $bold(h)_t$)],
      label-pos: 0.18,
      label-side: right,
      label-sep: 0.28cm,
    ),
    edge(
      <t-out>,
      <s-out>,
      "<->",
      stroke: 2.5pt + c-ink,
      label: text(size: sub-font, weight: "extrabold", fill: c-ink)[MSE $cal(L)$],
      label-fill: label-bg,
      label-sep: 0.14cm,
      label-side: center,
    ),
  ))

  v(eq-gap)
  align(center, text(size: loss-size, fill: c-ink)[
    $ cal(L) = 1/T sum_(t=0)^(T-1) [ 1/(H W D) ||hat(bold(Z))_t - bold(Z)^*||_F^2 + 1/D ||hat(bold(z))_t - bold(z)^*||^2 ] $
  ])
  v(eq-gap * 0.78)
  {
    set text(size: note-size, fill: c-body)
    set par(leading: 0.50em)
    [
      *Rollouts and compute:* Full-then-IID (F-IID) and Random-then-IID (R-IID) with truncated BPTT #box[($K = 2$, $p_"stop" = 0.5$, $EE[T] = 4$)] over 1B glimpses (13.2M ImageNet-21k scenes) in *#stats.pretrain_hours h on a single H100 GPU* (+#stats.teacher_export_hours h export of teacher features).
    ]
  }
}

// Booktabs comparison table (tab:active-vision-comparison).
#let sota-table(font-size: 23.4pt, inset-x: 0.24em, inset-y: 0.54em, note-size: 19.0pt) = {
  let ok = text(fill: c-policy, weight: "extrabold")[#sym.checkmark]
  let no = text(fill: c-canvas.lighten(8%), weight: "bold")[#sym.times]
  let na = text(fill: c-subtle)[—]
  // Match extrabold dagger width so "%" aligns vertically across rows.
  let dag-pad = hide(text(weight: "extrabold", super[†]))

  block(width: 100%, {
    set text(size: font-size, fill: c-ink)
    table(
      columns: (1.24fr, 1.04fr, 1.00fr, 1.00fr, 0.98fr, 1.24fr),
      stroke: none,
      inset: (x: inset-x, y: inset-y),
      align: (left + horizon, center + horizon, center + horizon, center + horizon, right + horizon, right + horizon),
      fill: (_, y) => if y == 6 { rgb("#f1f5f9") } else { none },
      table.hline(stroke: 2.2pt + c-ink),
      table.header(
        box(text(weight: "extrabold")[Model]),
        box(text(weight: "extrabold")[Dense features]),
        box(text(weight: "extrabold")[Variable zoom]),
        box(text(weight: "extrabold")[Task-agnostic]),
        box(text(weight: "extrabold")[ADE20K mIoU]),
        box(text(weight: "extrabold")[ImageNet-1k top-1]),
      ),
      table.hline(stroke: 1.2pt + c-ink),
      [Saccader @elsayedSaccaderImprovingAccuracy2019], no, no, no, [#na#dag-pad], [#stats.saccader_in1k],
      [AME (MAE) @AMEPardylRK0T23], ok, no, no, [#stats.ame_mae_ade#dag-pad], na,
      [AME (SETR) @AMEPardylRK0T23], ok, no, no, [#stats.ame_setr_ade#dag-pad], na,
      [AdaGlimpse @pardylAdaGlimpseActiveVisual2025], ok, ok, no, [#stats.adaglimpse_ade#dag-pad], [#stats.adaglimpse_in1k],
      [AdaptiveNN @wangEmulatingHumanlikeAdaptive2025], no, no, no, [#na#dag-pad], [#stats.adaptivenn_in1k],
      table.hline(stroke: 1.3pt + c-ink),
      [*CanViT-B (ours)*], ok, ok, ok,
      text(fill: c-ink, weight: "extrabold")[#stats.ade_best_pct#super[†]],
      [#stats.in1k_frozen_pct#super[†] / #text(fill: c-ink, weight: "extrabold")[#stats.in1k_ft_pct]],
      table.hline(stroke: 2.2pt + c-ink),
    )
    v(0.24cm)
    text(size: note-size, fill: c-muted)[
      #super[†]Frozen observer with linear probing. Fine-tuned ImageNet-1k (#stats.in1k_ft_pct) uses linear probing then fine-tuning@kumarFineTuningCanDistort2022.
    ]
  })
}

#let results-takeaways(font-size: 22.2pt, leading: 0.46em, item-gap: 0.80em) = {
  set text(size: font-size, fill: c-body)
  set par(leading: leading)
  set list(spacing: item-gap, indent: 0.05em, body-indent: 0.42em)
  [
    - *Perception was the bottleneck (Fig.~4A, 4B):* On ADE20K, a single full-scene glimpse (*#stats.ade_single_c32_pct*, 32²) beats #box[AME (SETR)] with *#stats.ade_flop_ratio fewer FLOPs*, and even the inverted Fine-to-Coarse (#pswatch("fine_to_coarse", [*F2C*])) policy beats prior active baselines.
    - *Policy and scale generalization (Fig.~4B, 4C):* CanViT-B transfers from pretraining (#box[$EE[T] = 4$], 32²) to #box[#stats.ade_max_t glimpses] #box[and 64²] canvases with frozen weights under unseen Coarse-to-Fine (#pswatch("coarse_to_fine", [*C2F*])) and Entropy-Guided C2F (#pswatch("entropy_coarse_to_fine", [*EG-C2F*])) policies #box[on ADE20K], and to ImageNet-1k (32², frozen and fine-tuned) where #pswatch("coarse_to_fine", [*C2F*]) leads.
    - *Fast policy training with RL (Fig.~4D):* Training a policy with #pswatch("q_learning", [Q-learning])@watkinsQlearning1992 or #pswatch("reinforce", [REINFORCE])@williamsSimpleStatisticalGradientfollowing1992 on frozen CanViT-B (#{stats.rl_grid}²) #box[with its ADE20K] probe takes *#box[\<#stats.rl_minutes_bound min]* on a single #stats.rl_device GPU (#stats.rl_device_mem_gb GB; #stats.rl_glimpses_k glimpses, #stats.rl_pretrain_share of pretraining); #pswatch("q_learning", [*Q-learning*]) outperforms every non-learned policy from #box[$t = 1$] to #box[$t = #stats.rl_last_t$].
  ]
}

#let canvas-res-takeaways(font-size: 22.0pt, leading: 0.46em, item-gap: 0.72em) = {
  set text(size: font-size, fill: c-body)
  set par(leading: leading)
  set list(spacing: item-gap, indent: 0.05em, body-indent: 0.42em)
  [
    - *Decoupled memory resolution (Fig.~5A, 5B):* On ADE20K, finer canvases boost small-object IoU even from a single 128² px glimpse, beating input-matched #box[DINOv3 ViT-B], and unlock large active gains under #pswatch("entropy_coarse_to_fine", [*EG-C2F*]).
    - *Low-FLOP Pareto frontier (Fig.~5C):* Varying timesteps on a frozen 32² or 64² canvas outperforms passive #box[DINOv3 ViT-B] (dashed, swept over input resolution) at low FLOP budgets.
  ]
}

#let qr-icon(path, h: 0.56cm, tint: none) = {
  let graphic = if tint == none {
    image(path, height: h)
  } else {
    let svg = read(path).replace("<path ", "<path fill=\"" + tint + "\" ")
    image(bytes(svg), format: "svg", height: h)
  }
  box(baseline: 0.14em, graphic)
}

#let qr-tile(img, title-content, sub, size: 6.35cm, accent: c-ink) = {
  align(center, stack(
    dir: ttb,
    spacing: 0pt,
    image(img, width: size, height: size),
    v(0.24cm),
    text(size: 18.2pt, weight: "extrabold", fill: accent, bottom-edge: "descender", title-content),
    v(0.14cm),
    text(size: 14.6pt, fill: c-muted, sub),
  ))
}

#let conclusion-and-qrs(qr-size: 6.35cm, font-size: 21.8pt, leading: 0.46em) = {
  let bullets = {
    set text(size: font-size, fill: c-body)
    set par(leading: leading)
    set list(spacing: 0.78em, indent: 0.05em, body-indent: 0.42em)
    [
      - *A general-purpose AVFM:* CanViT-B sets a new state of the art in active vision, generalizing with frozen weights across tasks, viewing policies, horizons, #box[and canvas] resolutions while enabling fast RL policy training.
      - *Passive-to-active dense latent distillation* advances active vision without RL during pretraining; future directions include video, foveated sensors, #box[and teacher-free] self-supervised pretraining.
    ]
  }

  // Matches site/index.html and site/css/page.css icon styling.
  let paper-title = [#qr-icon("/site/assets/logos/arxiv.svg", h: 0.54cm, tint: "#ef3b3b")#h(0.16cm)Paper]
  let code-title = [#qr-icon("/site/assets/logos/github.svg", h: 0.54cm)#h(0.13cm)Code & #qr-icon("/site/assets/logos/huggingface-color.svg", h: 0.58cm)#h(0.13cm)Weights]

  grid(
    columns: (1fr, auto, auto),
    column-gutter: (0.85cm, 0.80cm),
    align: (left + horizon, center + top, center + top),
    bullets,
    qr-tile("/site/assets/qr/paper.svg", paper-title, meta.arxiv_id, size: qr-size),
    qr-tile("/site/assets/qr/code.svg", code-title, meta.code_url, size: qr-size),
  )
}

// Footer aligned to the 3-column grid: Funding (Col 1) | Refs 1–4 (Col 2) | Refs 5–8 (Col 3).
#let poster-footer(height: 4.15cm, col1-w: poster-col-w, gutter: poster-gutter, accent: c-brand-grad) = {
  block(width: 100%, height: height, {
    rect(width: 100%, height: 2.5pt, fill: accent)
    v(0.28cm)
    grid(
      columns: (col1-w, 1fr),
      column-gutter: gutter,
      align: top,
      stack(
        dir: ttb,
        spacing: 0.28cm,
        grid(
          columns: (auto, 1fr, auto, 1fr, auto, 1fr, auto, 1fr, auto, 1fr, auto, 1fr, auto),
          align: center + horizon,
          image("/poster/assets/logos/nserc.svg", height: 1.36cm), [],
          image("/poster/assets/logos/cifar.svg", height: 1.12cm), [],
          image("/poster/assets/logos/alliance.svg", height: 1.48cm), [],
          image("/poster/assets/logos/calcul-quebec.png", height: 1.72cm), [],
          image("/poster/assets/logos/unique.png", height: 1.82cm), [],
          image("/poster/assets/logos/cambam.png", height: 1.32cm), [],
          image("/poster/assets/logos/vsrn.png", height: 1.58cm),
        ),
        {
          set par(leading: 0.44em)
          text(size: 14.8pt, fill: c-muted, funding_text)
        },
      ),
      stack(
        dir: ttb,
        spacing: 0.34cm,
        block(below: 0pt, text(size: 19pt, weight: "extrabold", fill: c-ink, bottom-edge: "descender")[References]),
        {
          show bibliography: it => {
            set text(size: 15.0pt, fill: c-muted)
            set par(leading: 0.42em, spacing: 0.42em)
            set block(spacing: 0.42em)
            show grid: set grid(row-gutter: 0.42em)
            it
          }
          box(
            height: 2.65cm,
            width: 100%,
            columns(2, gutter: gutter,
              bibliography("/paper/latex/references.bib", title: none, style: "/poster/compact_biblio_style.csl")
            ),
          )
        },
      ),
    )
  })
}
