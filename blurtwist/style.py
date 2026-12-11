"""One plot style for every figure (matplotlib, headless Agg backend), sized for a two-column paper.

  type      Helvetica (Arial / DejaVu Sans fallback), math in STIX; 6.5 pt for all text and 7 pt bold panel titles
            "(a) ...", at the size the figure is printed (column width 3.28 in). The drawn figures (figures_src) and the
            photo grids of the report use the same sizes.
  colours   colour-blind safe (Okabe-Ito): orange = ours, blue = learned baseline, grey = robot log and other
            references; light fill + dark edge for bars and bands
  axes      thin dark-grey frame on the left and bottom, ticks outward, a light solid grid behind the data
"""
import matplotlib
matplotlib.use("Agg")

COL_W, PAGE_W = 3.28, 6.875                      # column and page width of the CVPR template (in)
INK, GRID, GRIDTEXT = "#222222", "#E6E6E6", "#555555"
OURS, OURS_FILL = "#E69F00", "#FBE9C6"          # Okabe-Ito orange
BASE, BASE_FILL = "#0072B2", "#D6E8F4"          # Okabe-Ito blue
MUTED, MUTED_FILL = "#8C8C8C", "#EDEDED"
ROBOT = "#000000"
DEPTH_CMAP = "blurtwist_depth"                  # depth maps: near dark grey, far light grey (Figs. 1 and 4)


def _register():
    """Helvetica Bold / Oblique (matplotlib reads only face 0 of macOS's Helvetica.ttc) and the depth colour map."""
    import os
    from matplotlib import font_manager as fm, colormaps
    from matplotlib.colors import LinearSegmentedColormap
    if DEPTH_CMAP not in colormaps:
        colormaps.register(LinearSegmentedColormap.from_list(DEPTH_CMAP, ["#2B2B2B", "#E4E4E4"]))
    ttc = "/System/Library/Fonts/Helvetica.ttc"
    if not os.path.exists(ttc):
        return
    cache = os.path.expanduser("~/Library/Caches/blurtwist_fonts"); os.makedirs(cache, exist_ok=True)
    for idx, name in ((1, "Helvetica-Bold"), (2, "Helvetica-Oblique")):
        out = os.path.join(cache, name + ".ttf")
        if not os.path.exists(out):
            try:
                from fontTools.ttLib import TTCollection
            except ImportError:
                return
            TTCollection(ttc).fonts[idx].save(out)
        if out not in {f.fname for f in fm.fontManager.ttflist}:
            fm.fontManager.addfont(out)


_register()
PALETTE = {"blue": (BASE, BASE_FILL), "green": ("#009E73", "#D3EFE6"), "coral": ("#D55E00", "#F7DFCC"),
           "teal": ("#56B4E9", "#DDEFFA"), "purple": ("#CC79A7", "#F5E4EE"), "amber": (OURS, OURS_FILL),
           "gray": (MUTED, MUTED_FILL)}
DOWN, UP = r" $\downarrow$", r" $\uparrow$"


def apply():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 6.5, "axes.titlesize": 7, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 3,
        "axes.labelsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": GRIDTEXT, "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "xtick.color": GRIDTEXT, "ytick.color": GRIDTEXT,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2,
        "axes.grid": True, "axes.grid.axis": "both", "grid.color": GRID, "grid.linestyle": "-", "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "lines.linewidth": 1.1, "lines.markersize": 3.0, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
        "legend.columnspacing": 1.0, "figure.dpi": 150, "savefig.dpi": 400, "savefig.pad_inches": 0.01,
        "pdf.fonttype": 42, "image.interpolation": "nearest"})


def despine(ax, grid_axis="both"):
    """Left and bottom frame only, with a light grid behind the data (grid_axis None: no grid)."""
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDTEXT); ax.spines[s].set_linewidth(0.5)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls="-", lw=0.4, color=GRID, zorder=0)
