// Poster compilation of the CanViT rollout overview diagram with figure-prefixed
// panel labels ("1A", "1B") reusing paper/exporter/diagrams/canvit_overview_content.typ.
#set document(date: none)
#set page(width: 5.5in, height: 6.3cm, margin: (left: 0.035cm, right: 0.07cm, top: 0cm, bottom: 0cm))
#set text(font: ("Helvetica", "Liberation Sans"), size: 11pt)
#import "/paper/exporter/diagrams/canvit_overview_content.typ": canvit-overview-diagram

#let _dir = "/poster/dist/figures/canvit_overview/"
#let _coords = json("/poster/dist/figures/style_meta.json").overview_coords

#canvit-overview-diagram(
  scene-path: _dir + "scene.png",
  img-dir: _dir,
  coords-list: _coords,
  glimpse-width: 1.42cm,
  panel-prefix: "1",
  panel-label-size: 9.4pt,
)
