from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import AutoMinorLocator

INK = "#1d2a44"
RED = "#c8321e"
PAPER = "white"
GRID = "#d3e9de"
GRID_LW = (0.35, 0.15, 0.4)
WIDTH = {"single": 3.375, "double": 7.0}
MAX_MARKERS = 12

_ELL = {
    2: ("-", "o"),
    3: ((0, (5, 2)), "s"),
    4: ((0, (1, 1.5)), "^"),
    5: ((0, (5, 1.5, 1, 1.5)), "D"),
}

RC = {
    "font.family": "American Typewriter",
    "font.size": 8,
    "mathtext.fontset": "custom",
    "mathtext.rm": "American Typewriter",
    "mathtext.it": "American Typewriter",
    "mathtext.bf": "American Typewriter:bold",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "lines.markersize": 4,
    "legend.frameon": False,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "lines.linewidth": 0.95,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "axes.labelpad": 3.0,
    "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.prop_cycle": plt.cycler(color=[INK]),
    "axes.facecolor": PAPER, "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
}


def use():
    plt.rcParams.update(RC)


def halo(lw=1.1, pad=1.3):
    return [Stroke(linewidth=lw + pad, foreground=PAPER), Normal()]


def paper(ax):
    ax.set_axisbelow(True)
    if ax.get_xscale() == "linear":
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    if ax.get_yscale() == "linear":
        ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(which="major", color=GRID, lw=GRID_LW[0])
    ax.grid(which="minor", color=GRID, lw=GRID_LW[1], alpha=GRID_LW[2])


def panel(ax, i, x=0.04, y=0.93):
    ax.text(x, y, f"({'abcdefghij'[i]})", transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 1,
            bbox=dict(fc=PAPER, ec="none", pad=1))


def ell(l):
    ls, mk = _ELL[l]
    return dict(color=INK, marker=mk, mfc=PAPER, mec=INK, ls=ls)


def shade(f):
    r, g, b = (int(INK[i:i + 2], 16)/255 for i in (1, 3, 5))
    return (1 - f*(1 - r), 1 - f*(1 - g), 1 - f*(1 - b))


def every(n, target=MAX_MARKERS):
    return max(1, int(round(n/target)))


def theory(**kw):
    return dict(color=RED, lw=0.8, **kw)


def save(fig, path):
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
