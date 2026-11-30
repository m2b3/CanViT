// Poster-scale Canvas Attention Read-Write diagram (Panel 3A), adapted from
// paper/exporter/diagrams/canvas_attention_content.typ.

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let canvas-attention-panelA(
  img-dir: "/poster/dist/figures/canvas_attn",
  x-span: 34.0cm,
  y-step: 2.06cm,
) = {
  let C = (
    canvas: rgb("#e0483e"),
    glimpse: rgb("#2d6cdf"),
    prefix: rgb("#d8dde6"),
    ln: rgb("#b8e0b8"),
    rope: rgb("#b8c8d8"),
    proj: rgb("#e8c882"),
    sdpa: rgb("#e89060"),
    block: rgb("#d0a8e0"),
    stroke: rgb("#1e293b"),
    bound: rgb("#64748b"),
    read-bg: rgb("#f3f7fc"),
    write-bg: rgb("#fcf7f2"),
  )

  let imgs = (
    glimpse-in: img-dir + "/glimpse_before_read.png",
    glimpse-out: img-dir + "/glimpse_before_write.png",
    canvas-in: img-dir + "/canvas_in.png",
    canvas-out: img-dir + "/canvas_after_write.png",
  )

  // Large poster-scale boxes and typography sized cleanly inside the 43.0 cm column.
  let sz = (
    tok: 3.05cm,
    prefix-h: 0.90cm,
    sm-w: 2.24cm,
    sm-h: 1.32cm,
    rope-w: 4.42cm,
    sdpa-w: 4.15cm,
    sdpa-h: 2.95cm,
    blk-w: 3.90cm,
    blk-h: 2.75cm,
    plus-r: 0.60cm,
    r: 7pt,
    sw: 1.75pt,
    main-sw: 2.8pt,
    f: 23.2pt,
    fb: 25.5pt,
    fg: 35.5pt,
    ft: 30.0pt,
    box-inset: 0.40cm,
    layer-inset: 0.34cm,
  )

  let X = (
    g: 0.0, ln-g: 0.148, proj: 0.268, rope-g: 0.415,
    sdpa: 0.578, rope-c: 0.742, ln-c: 0.884, c: 1.0,
  )

  let Y = (
    tok-out: 0.34,
    write-out: 1.32,
    write: 2.34,
    blk: 2.38,
    read-out: 3.44,
    read: 4.50,
    tok-in: 5.34,
  )

  let off = (
    group-label-dx: 0.015,
    branch-dx: 0.056,
    out-dy: -0.14,
    sdpa-y: -0.50,
    k-y: -0.21,
    v-y: -0.79,
    prefix-dy-out: -0.66,
    prefix-dy-in: -0.66,
  )

  let ry = (r: Y.read + off.sdpa-y, ro: Y.read-out + off.out-dy, rk: Y.read + off.k-y, rv: Y.read + off.v-y)
  let wy = (w: Y.write + off.sdpa-y, wo: Y.write-out + off.out-dy, wk: Y.write + off.k-y, wv: Y.write + off.v-y)

  let mkbox(txt, fill, w, h, tfill: C.stroke, wt: "semibold") = rect(
    width: w, height: h, radius: sz.r, fill: fill, stroke: sz.sw + C.stroke, inset: 0pt,
    align(center + horizon, text(size: sz.f, fill: tfill, weight: wt, txt)),
  )
  let bigbox(txt, fill, w, h, tfill: C.stroke) = rect(
    width: w, height: h, radius: sz.r, fill: fill, stroke: sz.sw + C.stroke, inset: 0pt,
    align(center + horizon, text(size: sz.fb, fill: tfill, weight: "extrabold", txt)),
  )

  let smbox(txt, fill) = mkbox(txt, fill, sz.sm-w, sz.sm-h)
  let ropebox(txt, fill) = mkbox(txt, fill, sz.rope-w, sz.sm-h)
  let sdpa() = bigbox("SDPA", C.sdpa, sz.sdpa-w, sz.sdpa-h)
  let blk() = bigbox([ViT\ Blocks], C.block, sz.blk-w, sz.blk-h)
  let ln() = smbox("LN", C.ln)
  let W(s) = smbox($W_#s$, C.proj)
  let srope() = ropebox("SR-RoPE", C.rope)
  let plus() = circle(
    radius: sz.plus-r, fill: white, stroke: sz.sw + C.stroke, inset: 0pt,
    align(center + horizon, text(size: sz.fb, weight: "extrabold", "+")),
  )
  let prefixtok() = rect(
    width: sz.tok, height: sz.prefix-h, radius: sz.r, fill: C.prefix, stroke: sz.sw + C.stroke, inset: 0pt,
    align(center + horizon, text(size: sz.f, weight: "bold", "Prefix")),
  )

  let sized(pos, content, name, w, h) = node(pos, content, name: name, width: w, height: h)
  let prefixnode(pos, name) = sized(pos, prefixtok(), name, sz.tok, sz.prefix-h)
  let imgnode(pos, name, img) = sized(pos, image(img, width: sz.tok, height: sz.tok), name, sz.tok, sz.tok)
  let snode(pos, name) = sized(pos, sdpa(), name, sz.sdpa-w, sz.sdpa-h)
  let bnode(pos, name) = sized(pos, blk(), name, sz.blk-w, sz.blk-h)
  let pnode(pos, name) = sized(pos, plus(), name, sz.plus-r * 2, sz.plus-r * 2)

  let enc(nodes, fill, name: none, dash: none, inset: sz.box-inset) = node(
    enclose: nodes,
    stroke: if dash == none { sz.sw + C.bound } else { (dash: dash, thickness: sz.sw, paint: C.bound) },
    fill: fill,
    inset: inset,
    corner-radius: sz.r,
    name: name,
  )

  let spine(..a) = edge(..a, stroke: sz.main-sw + C.stroke)

  box(width: 100%, {
    place(top + left, dx: 0pt, dy: 0pt, text(size: 29pt, weight: "bold", fill: rgb("#0f172a"))[3A])
    align(right, diagram(
      spacing: (x-span, y-step),
      node-stroke: none,
      node-inset: 0pt,
      edge-stroke: sz.sw + C.stroke,

      // INPUT TOKENS
      prefixnode((X.g, Y.tok-in + off.prefix-dy-in), <gi-prefix>),
      imgnode((X.g, Y.tok-in), <gi>, imgs.glimpse-in),
      prefixnode((X.c, Y.tok-in + off.prefix-dy-in), <ci-prefix>),
      imgnode((X.c, Y.tok-in), <ci>, imgs.canvas-in),

      // STREAM LABELS (left-aligned beside glimpse tokens, right-aligned beside canvas tokens)
      ..{
        let label-dx = 0.068
        let lbl(side, fill, body) = box(
          width: 0pt,
          height: 0pt,
          place(side + horizon, box(width: 9cm, align(side, {
            set par(leading: 0.36em)
            text(size: sz.fg, weight: "extrabold", fill: fill, body)
          }))),
        )
        (
          node((X.g + label-dx, Y.tok-out + off.prefix-dy-out / 4), lbl(left, C.glimpse)[Updated\ glimpse]),
          node((X.c - label-dx, Y.tok-out + off.prefix-dy-out / 4), lbl(right, C.canvas)[Updated\ canvas]),
          node((X.g + label-dx, Y.tok-in + off.prefix-dy-in / 5), lbl(left, C.glimpse)[Glimpse]),
          node((X.c - label-dx, Y.tok-in + off.prefix-dy-in / 5), lbl(right, C.canvas)[Canvas]),
        )
      },

      // READ
      node((X.ln-g, ry.r), ln(), name: <lng-r>),
      node((X.proj, ry.r), W("Q"), name: <wq>),
      node((X.rope-g, ry.r), srope(), name: <rope-gr>),
      snode((X.sdpa, ry.r), <rd>),
      node((X.rope-c, ry.rk), srope(), name: <rope-cr>),
      node((X.ln-c, ry.r), ln(), name: <lnc-r>),
      node((X.sdpa, ry.ro), W("O"), name: <wo>),
      pnode((X.g, ry.ro), <pr>),

      // VIT BLOCKS
      bnode((X.g, Y.blk), <blk>),

      // WRITE
      node((X.ln-g, wy.w), ln(), name: <lng-w>),
      node((X.proj, wy.wk), W("K"), name: <wk>),
      node((X.proj, wy.wv), W("V"), name: <wv>),
      node((X.rope-g, wy.wk), srope(), name: <rope-gw>),
      snode((X.sdpa, wy.w), <wr>),
      node((X.rope-c, wy.w), srope(), name: <rope-cw>),
      node((X.ln-c, wy.w), ln(), name: <lnc-w>),
      node((X.sdpa, wy.wo), none, name: <wwo>),
      node((X.proj, wy.wo), none, name: <wsp>),
      pnode((X.c, wy.wo), <pw>),

      // OUTPUT TOKENS
      prefixnode((X.g, Y.tok-out + off.prefix-dy-out), <go-prefix>),
      imgnode((X.g, Y.tok-out), <go>, imgs.glimpse-out),
      prefixnode((X.c, Y.tok-out + off.prefix-dy-out), <co-prefix>),
      imgnode((X.c, Y.tok-out), <co>, imgs.canvas-out),

      // EDGES - READ
      edge(<gi>, (X.g, ry.r), <lng-r>, "->", corner: right),
      edge(<lng-r>, <wq>, "->"), edge(<wq>, <rope-gr>, "->"), edge(<rope-gr>, <rd>, "->"),
      edge(<ci>, (X.c, ry.r), <lnc-r>, "->", corner: left),
      edge(<lnc-r>, (X.ln-c - off.branch-dx, ry.r), (X.ln-c - off.branch-dx, ry.rk), <rope-cr>, "->"),
      edge(<rope-cr>, (X.sdpa, ry.rk), "->"),
      edge(<lnc-r>, (X.ln-c - off.branch-dx, ry.r), (X.ln-c - off.branch-dx, ry.rv), (X.sdpa, ry.rv), "->"),
      edge(<rd>, <wo>, "->"), edge(<wo>, <pr>, "->"),
      spine(<gi>, <pr>, "->"), spine(<pr>, <blk>, "->"),

      // EDGES - WRITE
      edge(<ci>, (X.c, wy.w), <lnc-w>, "->", corner: left),
      edge(<lnc-w>, <rope-cw>, "->"), edge(<rope-cw>, <wr>, "->"),
      edge(<blk>, (X.g, wy.w), <lng-w>, "->", corner: right),
      edge(<lng-w>, (X.ln-g + off.branch-dx, wy.w), (X.ln-g + off.branch-dx, wy.wk), <wk>, "->"),
      edge(<wk>, <rope-gw>, "->"), edge(<rope-gw>, (X.sdpa, wy.wk), "->"),
      edge(<lng-w>, (X.ln-g + off.branch-dx, wy.w), (X.ln-g + off.branch-dx, wy.wv), <wv>, "->"),
      edge(<wv>, (X.sdpa, wy.wv), "->"),
      edge(<wr>, (X.sdpa, wy.wo), <pw>, "->"),
      spine(<ci>, <pw>, "->"), spine(<pw>, <co>, "->"), spine(<blk>, <go>, "->"),

      // ENCLOSURES
      enc((<lng-r>, <wq>, <rope-gr>, <rd>, <rope-cr>, <lnc-r>, <wo>), C.read-bg, name: <rb>),
      node((X.ln-c - off.group-label-dx, ry.ro), text(size: sz.ft, weight: "extrabold", "Read")),

      enc((<lng-w>, <wk>, <wv>, <rope-gw>, <wr>, <rope-cw>, <lnc-w>, <wwo>, <wsp>), C.write-bg, name: <wb>),
      node((X.ln-g + off.group-label-dx, wy.wo + 0.08), text(size: sz.ft, weight: "extrabold", "Write")),

      enc((<rb>, <wb>, <blk>, <pr>, <pw>), none, dash: "dashed", inset: sz.layer-inset),
    ))
  })
}
