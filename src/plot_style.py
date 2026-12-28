"""Colours, fonts and sizes shared by all figures."""
import matplotlib

matplotlib.use("Agg")                          # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from config import CONDITIONS, FIGURES_DIR

COLUMN, PAGE = 3.5, 7.16                       # widths in an IEEE two-column paper [inch]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
CONDITION_COLOR = {1: BLUE, 2: ORANGE, 3: GREEN}
CONDITION_LABEL = {c: f"Condition {c} ({speed:g} Hz, {load} kN)" for c, (speed, load) in CONDITIONS.items()}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", BLUE, "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", [BLUE, "#f0f0f0", "#ec4647"])

# first font that is installed; DejaVu Serif comes with matplotlib
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Liberation Serif", "Times New Roman", "DejaVu Serif") if f in INSTALLED)

plt.rcParams.update({
    "font.family": FONT, "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "axes.axisbelow": True,
    "lines.linewidth": 1.1, "legend.frameon": False, "pdf.fonttype": 42,
    "figure.constrained_layout.use": True})


def save(fig, name):
    """Save a figure as PDF and PNG in figures/."""
    FIGURES_DIR.mkdir(exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"saved figures/{name}")
