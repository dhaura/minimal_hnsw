"""Shared style for the paper figures.
"""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W, TEXT_W = 3.33, 7.0  # inches: one column / full text width of the two-column layout
RECALL_MAX = 0.99  # recall sweeps in figures stop here (points above are dropped)
OUT = Path(__file__).resolve().parent.parent / "results" / "figures"  # data (.tsv / .tex) go here


def fig_dir():
    """Figure files (.pdf / .png) go to OUT/<name of the running fig_*.py script>/, one folder per figure."""
    import sys
    d = OUT / Path(sys.modules["__main__"].__file__).stem
    d.mkdir(parents=True, exist_ok=True)
    return d

# Series colors (2026-11-16): no orange and no black for data series (black = axes, text, outlines, reference lines).
# Okabe-Ito blue / bluish green / reddish purple ("pink") + Paul Tol muted wine / indigo. Pairwise OKLab dE x100:
# normal >= 18.7; protan / deutan / tritan >= 7.6 (green-pink, deutan; also separated by marker, fill and dash).
# Contrast on white: indigo 12.2, wine 8.7, blue 5.2, green 3.4, pink 3.1, yellow 2.4; grey 0.22-0.65 for B/W print.
# With yellow: normal dE >= 18.7, CVD >= 7.2 (pink-yellow, tritan).
BLACK = "#000000"
BLUE, WINE, INDIGO, GREEN, PINK = "#0072B2", "#882255", "#332288", "#009E73", "#CC79A7"
YELLOW = "#C9A400"  # SEISMIC only (user 2026-11-16): golden, not orange; 2.4:1 on white, so a thicker line
DATASET = {
    "msmarco_full": dict(label="MS MARCO v1", color=BLUE, marker="o", ls="-"),
    "nq_splade": dict(label="NQ", color=WINE, marker="s", ls="--"),
}
# Display names, also for datasets that only appear as panels (not in DATASET, whose scripts loop over it).
LABEL = {**{k: v["label"] for k, v in DATASET.items()}, "msmarco_v2_splade": "MS MARCO v2"}

# Methods (method-comparison figures; datasets are panels there): one color each plus its own marker, fill and dash.
# Ours: blue, solid, filled, thick. Weakest pair under CVD: green vs pink (deutan dE 7.6), separated by fill, marker and
# dash. GrassRMA shares blue with ours: thin, dash-dot, open marker.
OURS = "SparseHNSW"  # COGS's Model name in the result CSVs (drawn as "COGS")
METHOD = {
    OURS: dict(label="COGS", color=BLUE, marker="o", ls="-", mfc=BLUE, lw=1.5),
    "SEISMIC": dict(label="SEISMIC", color=YELLOW, marker="s", ls=(0, (4, 1.5)), lw=1.4),
    "kANNolo": dict(label="kANNolo", color=WINE, marker="^", ls=(0, (7, 2))),
    "PyANNS": dict(label="PyANNS", color=PINK, marker="v", ls=(0, (5, 1.5, 1, 1.5))),
    "SINDI": dict(label="SINDI", color=GREEN, marker="P", ls=(0, (1, 1.2)), mfc=GREEN),
    "GrassRMA": dict(label="GrassRMA", color=BLUE, marker="D", ls=(0, (4, 1.2, 1, 1.2, 1, 1.2)), lw=0.9),
}

# Kernel names in figures and tables: <kernel>-<values><layout>[-P]. Kernel: SS = sparse-sparse (merge join of the
# sorted query and row), SD = dense query array gathered at the row's IDs. Values: H = fp16, Q = u8. Layout: C = CSR
# (offset-indexed rows), F = fixed-size slots. -P = dimension overlap pruning (top-K IDs in slot line 0). Keys = layout
# names in the CSVs.
KNAME = {"merge": "SS-HC", "dense-fp16": "SD-HC", "packed": "SD-QC", "slots": "SD-QF", "inline16": "SD-QF-P"}
# Distance kernels / ladder rungs as lines; slots styled like ours, dimension overlap pruning (last step) in wine.
KERNEL = {
    "merge": dict(label=KNAME["merge"], color=INDIGO, marker="v", ls=":"),
    "dense-fp16": dict(label=KNAME["dense-fp16"], color=GREEN, marker="s", ls="--"),
    "packed": dict(label=KNAME["packed"], color=PINK, marker="D", ls="-."),
    "slots": dict(label=KNAME["slots"], color=BLUE, marker="o", ls="-", mfc=BLUE, lw=1.5),
    "inline16": dict(label=KNAME["inline16"], color=WINE, marker="^", ls="-", mfc=WINE, lw=1.5),
    "floor-mem": dict(label="Memory Floor", color=BLACK, marker=None, ls=(0, (1, 1)), lw=0.8),
}

plt.rcParams.update({
    "font.size": 8,  # font family: matplotlib default (DejaVu Sans), never overridden
    "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "lines.markersize": 4, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "in",
    "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "legend.frameon": False, "legend.handlelength": 2.2, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts (no Type 3)
    "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
    "axes.edgecolor": BLACK,
})


def line(ax, x, y, key, **kw):
    """Plot one series with its fixed style (DATASET key)."""
    s = DATASET[key]
    return ax.plot(x, y, color=s["color"], marker=s["marker"], ls=s["ls"], label=s["label"],
                   markerfacecolor="white", markeredgewidth=1.0, clip_on=False, **kw)


def method_line(ax, x, y, name, styles=None, **kw):
    """Plot one series with its fixed style (METHOD key, or a key of `styles`, e.g. KERNEL)."""
    s = (styles or METHOD)[name]
    return ax.plot(x, y, color=s["color"], marker=s["marker"], ls=s["ls"], label=s["label"], lw=s.get("lw", 1.1),
                   markerfacecolor=s.get("mfc", "white"), markeredgewidth=0.9, markersize=kw.pop("markersize", s.get("ms", 3.8)), **kw)


def recall_axis(ax, lo, ticks):
    """Recall x axis: data stop at RECALL_MAX, the axis runs on to 1.0 so no point or line end is clipped."""
    ax.set_xlim(lo, 1.0)
    ax.set_xticks(ticks, [f"{t:.2f}" for t in ticks])


# One panel per file (subfigures are laid out and lettered in LaTeX). SUB_W prints 1:1 at 0.32\textwidth, so these
# font sizes are the printed sizes; a panel placed wider or narrower scales with its width.
SUB_W = 2.3
PANEL_RC = {"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9.5,
            "lines.markersize": 4.5}


HALF_W = 1.65  # prints 1:1 at 0.48\columnwidth: two panels side by side in one column


def panels(rows, cols, w=HALF_W, h=1.45, **kw):
    """A grid of panels with the panel fonts, spaced so each can be saved alone (save_panels); no shared axes, so
    every panel keeps its own tick labels."""
    kw.pop("sharey", None)
    plt.rcParams.update(PANEL_RC)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w * 1.13, rows * h * 1.08), squeeze=False, **kw)
    fig.subplots_adjust(wspace=0.6, hspace=0.6)
    return fig, (axes[0] if rows == 1 else axes)


def save_panels(fig, axes, prefix, parts, legend=None, legend_w=COL_W, legend_kw=None):
    """Save each panel of `fig` alone as <prefix>_<parts[i]> (panels in row order), then the full figure (all panels,
    legend on top) as <prefix>; legend = (handles, labels, ncol) also goes alone to <prefix>_legend (legend_kw: extra
    fig.legend options, e.g. fontsize, for both)."""
    import numpy as np
    fig.legends.clear()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    every = list(np.ravel(axes))
    boxes = [ax.get_tightbbox(r).transformed(fig.dpi_scale_trans.inverted()).padded(0.03) for ax in every]
    for ax, part, bb in zip(every, parts, boxes):
        for other in every:  # hide the neighbors, so none of their labels reach into this panel's crop
            other.set_visible(other is ax)
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir() / f"{prefix}_{part}.{ext}", bbox_inches=bb)
        print(f"wrote {fig_dir() / prefix}_{part}.pdf / .png")
    for ax in every:  # the full figure: every panel, the shared legend above them
        ax.set_visible(True)
    if legend:
        fig.legend(legend[0], legend[1], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=legend[2],
                   **{"columnspacing": 1.6, "handlelength": 2.4, **(legend_kw or {})})
    save(fig, prefix)
    if legend:
        save_legend(legend[0], legend[1], f"{prefix}_legend", legend[2], w=legend_w, **(legend_kw or {}))


def save_legend(handles, labels, name, ncol, w=TEXT_W, **kw):
    """The legend shared by a set of panels, alone in its own file (placed above the subfigures in LaTeX)."""
    plt.rcParams.update(PANEL_RC)
    fig = plt.figure(figsize=(w, 0.3))
    fig.legend(handles, labels, loc="center", ncol=ncol, **{"columnspacing": 1.6, "handlelength": 2.4, **kw})
    save(fig, name)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir() / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {fig_dir() / name}.pdf / .png")
