import logging

import numpy as np
from canvit_pytorch.teacher import DINOV3_PATCH_SIZE
from matplotlib.axes import Axes
from matplotlib.figure import Figure as MplFigure
from matplotlib.ticker import FuncFormatter

from canvit_paper_exporter.ade20k import obj, seg
from canvit_paper_exporter.core import Figure
from canvit_paper_exporter.style import (
    PAPER_STYLE, PlotStyle,
    bottom_legend_with_header, linestyle_legend_handles, mean_and_ci,
    si_flops_label, three_panel_figure,
)

log = logging.getLogger(__name__)


# One color per output grid, the same in every panel.
GRID_COLORS: dict[int, str] = {
    8:  "#0F245C",
    16: "#0F7C83",
    32: "#B83292",
    64: "#EF7A1B",
}

LS_DV3 = "--"
LS_CV = "-"
NEUTRAL = "0.15"

FRONTIER_POLICY = "entropy_coarse_to_fine"

# The linestyle inline legend of panel A.
MODEL_LINESTYLE = {"DINOv3 ViT-B": LS_DV3, "CanViT-B": LS_CV}

# Panel C's logarithmic x-axis range.
PARETO_FLOPS_MIN = 9e9        # below the smallest CanViT c=8 cum_gflops at t=0
PARETO_XLIM_RIGHT_PAD = 3.25    # times the largest DINOv3 input's FLOPs; chosen by eye (CanViT's longest rollout ends at
                                # about 2.2 times)

# IoU / Δ panels share a log-scale x-axis from 0.1% to 100% scene area.
X_LOG_MIN = 1e-3

# DINOv3 ViT-B inputs labeled in panel C; their patch grids (8, 16, 32) are canvas grids of the legend.
DV3_ANNOTATE_INPUT_PX = (128, 256, 512)
DV3_BASELINE_ALPHA = 0.55
DV3_MARKER_SIZE = 10


def _pct_label(x: float, _pos: int) -> str:
    pct = x * 100
    return f"{pct:.1f}%" if pct < 1 else f"{pct:.0f}%"


def _inline_linestyle_legend(ax: Axes, *, style: PlotStyle = PAPER_STYLE) -> None:
    """Small inside-axes legend disambiguating DINOv3 (dashed) vs CanViT (solid).

    Vertically stacked, upper-left, half a point below LEGEND_SIZE so the legend
    doesn't crowd the data region. Panel A's serves the whole figure: panel C
    uses the same line styles, and its curves leave no free corner.
    """
    ax.legend(
        handles=linestyle_legend_handles(MODEL_LINESTYLE, {k: k for k in MODEL_LINESTYLE}, style=style),
        ncol=1, loc="upper left",
        fontsize=style.legend_size + style.inline_legend_offset, frameon=True,
        handlelength=1.8, handletextpad=0.25,
        borderpad=0.2, borderaxespad=0.0, labelspacing=0.3,
    )


def _plot_lowess(
    ax: Axes, curve: dict, color,
    *, x_grid: np.ndarray, linestyle: str, scale: float = 100.0, style: PlotStyle = PAPER_STYLE,
) -> None:
    smooth = np.array(curve["smooth"]) * scale
    ax.plot(x_grid, smooth, color=color, linewidth=style.line_width,
            linestyle=linestyle, alpha=style.line_alpha)
    lo = np.array(curve["ci_lo"]) * scale
    hi = np.array(curve["ci_hi"]) * scale
    ax.fill_between(x_grid, lo, hi, color=color, alpha=style.ci_alpha)


def _format_area_axis(ax: Axes, ylabel: str, *, style: PlotStyle = PAPER_STYLE) -> None:
    ax.set_xscale("log")
    ax.set_xlim(X_LOG_MIN, 1.0)
    n_decades = int(-np.log10(X_LOG_MIN)) + 1
    ax.set_xticks([10.0 ** -k for k in range(n_decades - 1, -1, -1)])
    ax.xaxis.set_major_formatter(FuncFormatter(_pct_label))
    ax.set_xlabel("GT mask area (% of scene)", fontsize=style.label_size)
    ax.set_ylabel(ylabel, fontsize=style.label_size)


def draw_passive(ax: Axes, obj: dict, *, style: PlotStyle = PAPER_STYLE) -> None:
    """Panel A: per-class IoU vs mask area. DINOv3 pinned at 128 px (dashed), CanViT t=0 per grid (solid)."""
    x_grid = np.array(obj["x_grid"])
    drawn_dv3 = 0
    for entry in obj["dv3"]:
        output_grid = entry["resolution"] // DINOV3_PATCH_SIZE
        if output_grid != 8:
            continue
        _plot_lowess(ax, entry, GRID_COLORS[output_grid], x_grid=x_grid, linestyle=LS_DV3, style=style)
        drawn_dv3 += 1
    drawn_cv = 0
    for entry in obj["canvit_t0"]:
        g = entry["canvas_resolution"]
        if g not in GRID_COLORS:
            continue
        _plot_lowess(ax, entry, GRID_COLORS[g], x_grid=x_grid, linestyle=LS_CV, style=style)
        drawn_cv += 1
    log.info("panel A: %d DINOv3 curves + %d CanViT t=0 curves", drawn_dv3, drawn_cv)

    _format_area_axis(ax, "IoU", style=style)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Passive (128² px input)", fontsize=style.title_size, fontweight="bold")
    _inline_linestyle_legend(ax, style=style)


def draw_delta(ax: Axes, obj: dict, *, style: PlotStyle = PAPER_STYLE) -> None:
    """Panel B: Δ IoU (t_late - t_early) per canvas grid (CanViT only)."""
    x_grid = np.array(obj["x_grid"])
    drawn = 0
    for entry in obj["canvit_delta"]:
        g = entry["canvas_resolution"]
        if g not in GRID_COLORS:
            continue
        _plot_lowess(ax, entry, GRID_COLORS[g], x_grid=x_grid, linestyle=LS_CV, style=style)
        drawn += 1
    ax.axhline(0, color="0.5", linewidth=0.5, linestyle=":", zorder=0)
    log.info("panel B: %d Δ curves", drawn)

    t0 = obj["plotting"]["t_delta_early"]
    t1 = obj["plotting"]["t_delta_late"]
    _format_area_axis(ax, rf"IoU($t={t1}$) − IoU($t={t0}$)", style=style)
    ax.set_title("Active", fontsize=style.title_size, fontweight="bold")


def draw_pareto(ax: Axes, ade20k: dict, *, style: PlotStyle = PAPER_STYLE) -> None:
    """Panel C: EG-C2F Pareto frontier, one line per canvas grid. DINOv3 ViT-B
    probe sweep overlaid as a dashed reference with annotated scatter at the
    three powers-of-two inputs (matches the panel A/B canvas-grid legend)."""
    drawn = 0
    for entry in ade20k["policy_curves"]:
        if entry["policy"] != FRONTIER_POLICY:
            continue
        g = entry["canvas_grid"]
        if g not in GRID_COLORS:
            continue
        pts = entry["per_timestep"]
        flops = np.array([p["cum_gflops"] for p in pts]) * 1e9
        mean_and_ci(ax, flops, pts, n_runs=entry["n_runs"], color=GRID_COLORS[g], zorder=3,
                    linestyle=LS_CV, alpha=style.line_alpha, style=style)
        drawn += 1
    log.info("panel C: %d Pareto curves", drawn)

    dv3b = sorted(
        (r for r in ade20k["probe_table"] if r["model"] == "DINOv3 ViT-B/16"),
        key=lambda r: r["gflops"],
    )
    assert dv3b, "no DINOv3 ViT-B/16 rows in ade20k_seg's probe_table"
    gf = np.array([r["gflops"] for r in dv3b]) * 1e9
    miou = [r["miou_pct"] for r in dv3b]
    ax.plot(gf, miou, color=NEUTRAL, linewidth=style.line_width,
            linestyle=LS_DV3, alpha=DV3_BASELINE_ALPHA, zorder=1)
    marker_size = DV3_MARKER_SIZE * style.marker_scale
    for r in dv3b:
        # Output grids outside the canvas-grid legend draw neutral.
        dot_color = GRID_COLORS.get(r["output_grid"], NEUTRAL)
        annotated = r["input_px"] in DV3_ANNOTATE_INPUT_PX
        ax.scatter(
            [r["gflops"] * 1e9], [r["miou_pct"]],
            s=marker_size if annotated else marker_size * 0.55,
            color=dot_color, zorder=4,
        )
        if annotated:
            # Labels beside their points, inside the axes and clear of the curves: the largest input's to the left,
            # raised above the dashed line that reaches its point from below; the smallest's below and to the right;
            # the others to the right.
            if r["input_px"] == max(DV3_ANNOTATE_INPUT_PX):
                offset, ha, va = (-5, 2), "right", "center"
            elif r["input_px"] == min(DV3_ANNOTATE_INPUT_PX):
                offset, ha, va = (4, -2), "left", "top"
            else:
                offset, ha, va = (5, 0), "left", "center"
            ax.annotate(
                rf"${r['input_px']}^2$ px",
                xy=(r["gflops"] * 1e9, r["miou_pct"]),
                xytext=offset, textcoords="offset points", ha=ha, va=va,
                fontsize=style.legend_size - 1, color=NEUTRAL,
            )
    log.info("panel C: %d DINOv3 ViT-B probe rows (%d annotated)",
             len(dv3b), sum(1 for r in dv3b if r["input_px"] in DV3_ANNOTATE_INPUT_PX))

    ax.set_xscale("log")
    ax.set_xlim(left=PARETO_FLOPS_MIN, right=float(max(gf)) * PARETO_XLIM_RIGHT_PAD)
    ax.xaxis.set_major_formatter(FuncFormatter(si_flops_label))
    ax.set_xlabel("Cumulative FLOPs", fontsize=style.label_size)
    ax.set_ylabel("ADE20K mIoU", fontsize=style.label_size)
    ax.set_ylim(bottom=25, top=50)  # room under the 128² px point for its label
    ax.set_yticks([30, 40, 50])
    ax.set_title("Pareto frontier", fontsize=style.title_size, fontweight="bold")


def add_grid_legend(fig: MplFigure, *, style: PlotStyle = PAPER_STYLE) -> None:
    """Shared bottom legend listing the four output patch grids."""
    bottom_legend_with_header(
        fig, header="Output patch grid:",
        entries=[(GRID_COLORS[g], rf"${g}^2$") for g in sorted(GRID_COLORS)],
        style=style,
    )


def plot(iou_vs_obj: dict, ade20k: dict) -> MplFigure:
    log.info("ade20k_iou_vs_obj: %d DINOv3 curves, %d CanViT t=0, %d CanViT Δ",
             len(iou_vs_obj["dv3"]), len(iou_vs_obj["canvit_t0"]), len(iou_vs_obj["canvit_delta"]))

    fig, axs = three_panel_figure()
    draw_passive(axs[0], iou_vs_obj)
    draw_delta(axs[1], iou_vs_obj)
    draw_pareto(axs[2], ade20k)
    add_grid_legend(fig)
    return fig


figure = Figure(name="resolution_and_mask_size", plot=plot, datasets=(obj.dataset, seg.dataset))
