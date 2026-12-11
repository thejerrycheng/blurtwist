"""One plot style for every figure (matplotlib, headless Agg backend).

  colours   one saturated line + one light fill per category; orange marks our method, blue the learned baseline
  type      SF Pro for labels, ticks and legends; Helvetica Bold for panel titles (blurtwist/fonts.py), with a
            Helvetica / Arial / DejaVu Sans fallback; math in STIX. title 8.5 pt, labels 8 pt, ticks/legend 7 pt
  axes      top and right spines hidden, left and bottom #888888 at 0.6 pt; one dotted grid axis behind the data
Every figure saved through matplotlib passes through fonts.apply_diagram_fonts first (Figure.savefig is wrapped).
"""
import os

import matplotlib
matplotlib.use("Agg")

INK, GRID, GRIDTEXT = "#2B2B2B", "#DADCE0", "#888888"
PALETTE = {"blue": ("#3B6CA8", "#EAF2FB"), "green": ("#4E8C5A", "#EAF6EC"), "coral": ("#B45B52", "#FBECEC"),
           "teal": ("#3A9A94", "#E1F0EF"), "purple": ("#7C5AA6", "#EFE9F5"), "amber": ("#B8893E", "#FBF1E0"),
           "gray": ("#6B7280", "#EEF0F3")}
APPLE_ORANGE = "#FF9500"
OURS = APPLE_ORANGE
OURS_FILL = "#FFF1DC"
BASE, BASE_FILL = PALETTE["blue"]
MUTED, MUTED_FILL = PALETTE["gray"]
DOWN, UP = r" $\downarrow$", r" $\uparrow$"


def _register_helvetica_faces():
    """matplotlib reads only face 0 of macOS's Helvetica.ttc; register the bold / oblique faces from a user cache."""
    ttc = "/System/Library/Fonts/Helvetica.ttc"
    if not os.path.exists(ttc):
        return
    from matplotlib import font_manager as fm
    cache = os.path.expanduser("~/Library/Caches/mb_style_fonts"); os.makedirs(cache, exist_ok=True)
    for idx, name in ((1, "Helvetica-Bold"), (2, "Helvetica-Oblique"), (3, "Helvetica-BoldOblique")):
        out = os.path.join(cache, name + ".ttf")
        if not os.path.exists(out):
            try:
                from fontTools.ttLib import TTCollection
            except ImportError:
                return
            TTCollection(ttc).fonts[idx].save(out)
        if out not in {f.fname for f in fm.fontManager.ttflist}:
            fm.fontManager.addfont(out)


_register_helvetica_faces()
_wrapped = False


def _wrap_savefig():
    """Run fonts.apply_diagram_fonts and despine on every figure before it is written."""
    global _wrapped
    if _wrapped:
        return
    from matplotlib.figure import Figure
    from blurtwist import fonts
    orig = Figure.savefig

    def savefig(self, *a, **k):
        if not getattr(self, "_mb_fonts_done", False):
            for ax in self.axes:                     # data panels only (image panels and colour bars excluded)
                if ax.axison and not hasattr(ax, "_colorbar") and not ax.get_images():
                    despine(ax, "y" if any(gl.get_visible() for gl in ax.get_xgridlines() + ax.get_ygridlines()) else None)
            try:
                fonts.apply_diagram_fonts(self)
            except FileNotFoundError:        # no SF Pro on this machine: keep the Helvetica fallback
                pass
            self._mb_fonts_done = True
        return orig(self, *a, **k)
    Figure.savefig = savefig
    _wrapped = True


def apply():
    from blurtwist import fonts
    from matplotlib import font_manager
    for prop in fonts.sf_pro().values():
        font_manager.fontManager.addfont(prop.get_file())
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["SF Pro Figure", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 3,
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": GRIDTEXT, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linestyle": ":", "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.3, "lines.markersize": 3.5, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
        "pdf.fonttype": 42, "image.interpolation": "nearest"})
    _wrap_savefig()


def despine(ax, grid_axis="y"):
    """Hide top/right spines, grey left/bottom, one dotted grid axis behind the data (None: no grid)."""
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDTEXT); ax.spines[s].set_linewidth(0.6)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, ls=":", lw=0.6, color=GRID, zorder=0)
