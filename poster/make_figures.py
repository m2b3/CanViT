"""Build poster-native vector PDF figures using paper/exporter drawing primitives.

Every figure is plotted at `COLUMN_WIDTH_CM / POSTER_SCALE` with a shared
PlotStyle so placing each PDF at column width on the 136 × 88 cm poster scales
all axis labels, ticks, legends, titles, and panel labels (1A–5C) uniformly.

Also extracts embedded PNGs from `canvit_overview.pdf` and
`canvas_attention_combined.pdf` and writes `style_meta.json` (policy colors and
overview coordinates) so Typst reads them from one authoritative place.

Run from the repository root:
    uv run --project paper/exporter python poster/make_figures.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

from canvit_paper_exporter import main_results
from canvit_paper_exporter.ade20k import mask_size
from canvit_paper_exporter.core import load_json, save_figure
from canvit_paper_exporter.flops import canvas_attn_rhs
from canvit_paper_exporter.paths import export_json
from canvit_paper_exporter.style import (
    LEARNED_POLICY_STYLES,
    POLICY_STYLES,
    PlotStyle,
    three_panel_figure,
    two_by_two_figure,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "poster" / "dist" / "figures"

CM_PER_INCH = 2.54
POSTER_SCALE = 2.50
COLUMN_WIDTH_CM = 43.0

# Order of embedded images inside the exported paper diagrams.
_CANVAS_ATTN_IMG_NAMES = (
    "glimpse_before_read.png",
    "canvas_in.png",
    "glimpse_before_write.png",
    "canvas_after_write.png",
)
_OVERVIEW_COORDS = (
    "s0.5_c-0.4_-0.4",
    "s0.4_c-0.2_0.6",
    "s0.3_c0.6_-0.6",
    "s0.2_c0.7_0.5",
)
_OVERVIEW_IMG_NAMES = (
    "scene.png",
    *(f"g{i}_glimpse_{c}.png" for i, c in enumerate(_OVERVIEW_COORDS)),
    *(f"g{i}_canvas.png" for i in range(len(_OVERVIEW_COORDS))),
    *(f"g{i}_change.png" for i in range(len(_OVERVIEW_COORDS))),
)


def _fig_in(target_cm: float) -> float:
    return target_cm / (CM_PER_INCH * POSTER_SCALE)


POSTER_STYLE = PlotStyle(
    label_size=9.2,
    tick_size=8.2,
    legend_size=8.2,
    title_size=9.6,
    line_width=2.15,
    line_alpha=0.86,
    ci_alpha=0.18,
    abc_x=-0.05,
    abc_y=1.01,
    abc_size=11.6,
    legend_space=3.7,
    marker_scale=1.7,
    inline_legend_offset=-0.25,
)

POSTER_STYLE_3PANEL = replace(
    POSTER_STYLE,
    abc_x=-0.22,
    abc_y=1.09,
    abc_prefix="5",
    inline_legend_offset=-0.3,
)


def _extract_pdf_pngs(
    src_pdf: Path,
    dst_dir: Path,
    names: tuple[str, ...],
    *,
    drop_grayscale: bool = False,
) -> Path:
    """Extract lossless embedded PNGs from `src_pdf` into `dst_dir` in stream order."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "img"
        subprocess.run(
            ["pdfimages", "-png", str(src_pdf), str(prefix)],
            check=True,
            capture_output=True,
        )
        extracted = sorted(Path(tmp).glob("img-*.png"))
        if drop_grayscale:
            extracted = [p for p in extracted if Image.open(p).mode != "L"]
        if len(extracted) != len(names):
            raise RuntimeError(
                f"Expected {len(names)} embedded PNGs in {src_pdf}, found {len(extracted)}"
            )
        for src, name in zip(extracted, names, strict=True):
            (dst_dir / name).write_bytes(src.read_bytes())
    return dst_dir


def write_style_meta(out_dir: Path) -> Path:
    """Export policy colors and overview coordinates for Typst templates."""
    policy_colors = {
        **{k: v["color"] for k, v in POLICY_STYLES.items()},
        **{k: v["color"] for k, v in LEARNED_POLICY_STYLES.items()},
    }
    meta = {
        "policy_colors": policy_colors,
        "overview_coords": list(_OVERVIEW_COORDS),
    }
    path = out_dir / "style_meta.json"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def build_canvit_overview_1ab(out_dir: Path) -> Path:
    """Compile Figure 1 (1A, 1B) via Typst reusing canvit_overview_content.typ."""
    _extract_pdf_pngs(
        REPO_ROOT / "paper" / "exports" / "canvit_overview.pdf",
        out_dir / "canvit_overview",
        _OVERVIEW_IMG_NAMES,
        drop_grayscale=True,
    )
    pdf = out_dir / "canvit_overview_1ab.pdf"
    subprocess.run(
        [
            "typst", "compile",
            "--root", str(REPO_ROOT),
            str(REPO_ROOT / "poster" / "canvit_overview_1ab.typ"),
            str(pdf),
        ],
        check=True,
    )
    return pdf


def build_canvas_attention_bc_1x2(out_dir: Path) -> Path:
    """Side-by-side Panels 3B and 3C placed below Panel 3A at column width."""
    fig, (ax_b, ax_c) = plt.subplots(1, 2, figsize=(_fig_in(COLUMN_WIDTH_CM), _fig_in(15.8)))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.79, bottom=0.20, wspace=0.35)
    ca_style = replace(POSTER_STYLE, line_width=1.65, marker_scale=1.5)
    canvas_attn_rhs.draw_total_flops(
        ax_b, style=ca_style, show_xlabel=True, legend_size=7.3,
        legend_columnspacing=1.2, box_aspect=None,
    )
    canvas_attn_rhs.draw_flop_ratio(
        ax_c, style=ca_style, legend_size=7.7, box_aspect=None,
    )
    ax_c.set_ylim(0.4, 16.4)
    if (leg := ax_c.get_legend()) is not None:
        leg.set_bbox_to_anchor((0.025, 0.99), transform=ax_c.transAxes)
    for ax, letter in [(ax_b, "3B"), (ax_c, "3C")]:
        ax.text(
            -0.23, 1.25, letter, transform=ax.transAxes,
            va="top", ha="left", fontsize=POSTER_STYLE.abc_size, fontweight="bold",
        )
    pdf = out_dir / "canvas_attention_bc_1x2.pdf"
    save_figure(fig, pdf=pdf)
    plt.close(fig)
    return pdf


def build_main_results_2x2(out_dir: Path) -> Path:
    """2×2 main results (Panels 4A–4D) calibrated for column width."""
    ade20k = load_json(export_json("ade20k_seg"))
    frozen = load_json(export_json("in1k_clf_frozen"))
    finetuned = load_json(export_json("in1k_clf_finetuned"))
    learned = load_json(export_json("learned_policies"))
    style = replace(POSTER_STYLE, abc_prefix="4")
    fig, axs = two_by_two_figure(
        figwidth=_fig_in(COLUMN_WIDTH_CM), refaspect=1.70, style=style,
    )
    main_results.draw_frontier(axs[0], ade20k, style=style)
    main_results.draw_ade20k_policies(axs[1], ade20k, style=style)
    main_results.draw_in1k(axs[2], frozen, finetuned, style=style)
    main_results.draw_learned(axs[3], ade20k, learned, style=style)
    axs[2].set_ylabel("ImageNet-1k top-1", fontsize=style.label_size)
    axs[3].set_ylabel(f"ADE20K mIoU ({learned['recipe']['canvas_grid']}²)", fontsize=style.label_size)
    main_results.add_policy_legend(fig, rows=True, style=style)
    pdf = out_dir / "main_results_2x2.pdf"
    save_figure(fig, pdf=pdf)
    plt.close(fig)
    return pdf


def build_resolution_1x3(out_dir: Path) -> Path:
    """1×3 canvas-resolution analysis (Panels 5A–5C) calibrated for column width."""
    iou_vs_obj = load_json(export_json("ade20k_iou_vs_obj"))
    ade20k = load_json(export_json("ade20k_seg"))
    fig, axs = three_panel_figure(
        figwidth=_fig_in(COLUMN_WIDTH_CM), refaspect=1.26, style=POSTER_STYLE_3PANEL,
    )
    mask_size.draw_passive(axs[0], iou_vs_obj, style=POSTER_STYLE_3PANEL)
    mask_size.draw_delta(axs[1], iou_vs_obj, style=POSTER_STYLE_3PANEL)
    mask_size.draw_pareto(axs[2], ade20k, style=POSTER_STYLE_3PANEL)
    mask_size.add_grid_legend(fig, style=POSTER_STYLE_3PANEL)
    pdf = out_dir / "resolution_1x3.pdf"
    save_figure(fig, pdf=pdf)
    plt.close(fig)
    return pdf


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    for chatty in ("fontTools", "httpx"):
        logging.getLogger(chatty).setLevel(logging.WARNING)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = write_style_meta(OUT_DIR)
    log.info("wrote %s", meta_path.relative_to(REPO_ROOT))
    pca_dir = _extract_pdf_pngs(
        REPO_ROOT / "paper" / "exports" / "canvas_attention_combined.pdf",
        OUT_DIR / "canvas_attn",
        _CANVAS_ATTN_IMG_NAMES,
    )
    log.info("extracted canvas_attn PCA PNGs -> %s", pca_dir.relative_to(REPO_ROOT))
    for fn in (
        build_canvit_overview_1ab,
        build_canvas_attention_bc_1x2,
        build_main_results_2x2,
        build_resolution_1x3,
    ):
        pdf = fn(OUT_DIR)
        log.info("wrote %s", pdf.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
