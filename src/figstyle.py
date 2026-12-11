"""Shared style for all figures of the report.

Every plot script calls apply() before it creates a figure and save() to write
it. Widths are given in inches and taken from the text width of the report
(\\the\\textwidth = 455.24 pt), so a figure included with
\\includegraphics[width=\\textwidth]{...} (or 0.49\\textwidth for HALF) is
shown at its real size and the fonts match the text.

Fonts: Computer Modern (cmr10 and the matching math font, both shipped with
matplotlib), so no LaTeX installation is needed.

Colors are fixed per meaning and used the same way in every figure:
  regimes    data only, physics only, hybrid
  variants   hybrid with physics on all fields / only on the labeled fields
  ordered    one hue from light to dark, e.g. for the number of fields
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Font subsetting for the PDF warns about the old timestamps in cmr10.ttf.
logging.getLogger("fontTools").setLevel(logging.ERROR)

TEXT_WIDTH = 455.24408 / 72.27  # inches
FULL = TEXT_WIDTH
HALF = 0.49 * TEXT_WIDTH

INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
FRONT = "#9ca3af"
FEM = "#2a78d6"  # blue: clearly apart from the orange of the hybrid regime

REGIME_COLORS = {"data": INK, "physics": "#1baf7a", "hybrid": "#eb6834"}
REGIME_MARKERS = {"data": "o", "physics": "D", "hybrid": "s"}
# "deeponet_grid": DeepONet with the PDE residual on the grid (finite
# differences, as for the PINO) instead of autograd.
ARCH_LINESTYLES = {"deeponet": "-", "deeponet_grid": ":", "fno": "--"}
ARCH_LABELS = {"deeponet": "DeepONet", "deeponet_grid": "DeepONet, grid residual",
               "fno": "FNO / PINO"}
VARIANT_COLORS = {"all": "#2a78d6", "matched": "#7c3aed"}
SERIES = "#2a78d6"
BLUES = ["#a9cbf4", "#6aa5ec", "#2a78d6", "#1a4f93", "#10325e"]

FONT_SIZE = 9
SMALL = 8
TINY = 7


def apply():
    """Set the matplotlib defaults for report figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,  # cmr10 has no Unicode minus sign
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "axes.titlesize": FONT_SIZE,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "legend.fontsize": SMALL,
        "legend.frameon": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
    })


def ordered_colors(n):
    """n shades of one blue hue from light to dark, for an ordered quantity."""
    cmap = plt.get_cmap("Blues")
    if n == 1:
        return [cmap(0.8)]
    return [cmap(0.35 + 0.6 * i / (n - 1)) for i in range(n)]


def panel_label(ax, text):
    """Panel label such as '(a)' at the top left, outside the axes."""
    ax.set_title(text, loc="left", fontsize=FONT_SIZE, color=INK, pad=4)


def save(fig, out_dir, name):
    """Write name.pdf (for the report) and name.png (for a quick look)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    return out_dir / f"{name}.pdf"


def field_panel(fig, ax, field, title, cmap, symmetric=False, vmax=None,
                colorbar="bottom"):
    """One 2D field on the unit square, optionally with its own colorbar.

    field has axis 0 = x, so it is transposed for imshow. With symmetric=True
    the color scale is centered at zero (for errors and residuals); vmax sets
    a common limit for several panels. colorbar: "bottom", "right" or None
    (then use add_colorbar for a shared one). Returns the image.
    """
    if symmetric:
        vmax = vmax if vmax is not None else np.nanmax(np.abs(field))
        vmin = -vmax
    else:
        vmin = None
    im = ax.imshow(field.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
                   vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=TINY, pad=3)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.tick_params(labelsize=TINY, length=2, pad=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    if colorbar is not None:
        add_colorbar(fig, im, ax, orientation="horizontal" if colorbar == "bottom"
                     else "vertical")
    return im


def add_colorbar(fig, im, axes, orientation="vertical", label=None):
    """Colorbar for one image, placed next to one axes or a list of axes."""
    if orientation == "horizontal":
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.06,
                            pad=0.04, aspect=15)
        offset = cbar.ax.xaxis.get_offset_text()
    else:
        cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.05,
                            pad=0.03, aspect=12)
        offset = cbar.ax.yaxis.get_offset_text()
    cbar.ax.tick_params(labelsize=TINY - 1, length=2, pad=1)
    cbar.formatter.set_powerlimits((-2, 2))
    cbar.update_ticks()
    offset.set_fontsize(TINY - 1)
    cbar.outline.set_linewidth(0.4)
    if label:
        cbar.set_label(label, fontsize=TINY)
    return cbar


def place_labels(fig, ax, items, fontsize=TINY - 1, marker_radius=3.0, merge_pt=7.0):
    """Put short labels next to points without overlapping each other or points.

    items: list of (x, y, text, color, series) in data coordinates, in order of
    priority. Points of the same series that lie closer than merge_pt points
    get one joint label ("16-512" for a run of neighbors, "16, 64" otherwise).
    Each label tries eight directions at growing distances and takes the first
    position inside the axes that overlaps no earlier label and no point; far
    labels get a thin leader line. Call after the layout is final (draw the
    figure and switch off the layout engine first).
    """
    from matplotlib.transforms import Bbox

    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    r = marker_radius * px_per_pt
    disp = ax.transData.transform([(it[0], it[1]) for it in items])

    # Merge close points of one series into one label.
    groups = []
    for (x, y, text, color, series), (px, py) in zip(items, disp):
        for g in groups:
            if g["series"] == series and any(
                    np.hypot(px - qx, py - qy) < merge_pt * px_per_pt for qx, qy in g["disp"]):
                g["texts"].append(text)
                g["disp"].append((px, py))
                g["data"].append((x, y))
                break
        else:
            groups.append({"series": series, "color": color, "texts": [text],
                           "disp": [(px, py)], "data": [(x, y)]})

    point_boxes = [Bbox.from_extents(px - r, py - r, px + r, py + r) for px, py in disp]
    axes_box = ax.get_window_extent(renderer)
    directions = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    ha = {1: "left", -1: "right", 0: "center"}
    va = {1: "bottom", -1: "top", 0: "center"}
    placed = []
    for g in groups:
        texts = g["texts"]
        if len(texts) == 1:
            label = texts[0]
        elif all(t.isdigit() for t in texts):
            label = f"{texts[0]}$-${texts[-1]}" if len(texts) > 2 else ", ".join(texts)
        else:
            label = ", ".join(texts)
        # Anchor: the point of the group that is farthest up and right.
        anchor = max(g["data"], key=lambda d: (d[1], d[0]))
        ann = ax.annotate(label, anchor, textcoords="offset points", xytext=(0, 0),
                          fontsize=fontsize, color=g["color"], zorder=5)
        ann.set_in_layout(False)
        best = None
        for dist in (2.5, 5, 9, 14, 20):
            for dx, dy in directions:
                ann.set_position((dx * dist, dy * dist))
                ann.set_ha(ha[dx])
                ann.set_va(va[dy])
                box = ann.get_window_extent(renderer)
                inside = axes_box.contains(box.x0, box.y0) and axes_box.contains(box.x1, box.y1)
                hits = sum(box.overlaps(b) for b in placed + point_boxes)
                if inside and (best is None or hits < best[0]):
                    best = (hits, dist, dx, dy)
                if inside and hits == 0:
                    break
            if best is not None and best[0] == 0:
                break
        hits, dist, dx, dy = best if best is not None else (0, 2.5, 1, 1)
        ann.remove()
        arrow = ({"arrowstyle": "-", "color": g["color"], "lw": 0.4,
                  "shrinkA": 0.5, "shrinkB": 2.5} if dist >= 9 else None)
        ann = ax.annotate(label, anchor, textcoords="offset points",
                          xytext=(dx * dist, dy * dist), fontsize=fontsize,
                          color=g["color"], ha=ha[dx], va=va[dy], zorder=5,
                          arrowprops=arrow)
        ann.set_in_layout(False)
        placed.append(ann.get_window_extent(renderer))
