"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#d5ddff", "#9aa6f0", "#6474e5", "#3a45a0", "#24244a"])
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update({
        "font.family": "Archivo", "font.size": 11, "mathtext.fontset": "cm",
        "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": FAINT, "xtick.color": SOFT, "ytick.color": SOFT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6,
        "axes.titlesize": 11.5, "axes.titleweight": 600, "axes.titlelocation": "left", "axes.titlepad": 10,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 10.5, "legend.labelcolor": INK,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
        "figure.dpi": 110, "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
        "figure.constrained_layout.use": False,
    })  # fmt: skip


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def forest(ax, effects, colours=None, show=None) -> None:
    """Estimates as dots with their 95% ranges, one line each. An effect has a name, an estimate, a low and a high."""
    show = show or (lambda e: f"{e.estimate:+.2f}")
    for i, e in enumerate(effects):
        p, c = len(effects) - 1 - i, colours[i] if colours else BLUE
        ax.plot([e.low, e.high], [p, p], color=c, lw=2)
        ax.plot(e.estimate, p, "o", ms=9, color=c, mec="white", mew=1.6)
        ax.annotate(
            show(e),
            (e.high, p),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            fontsize=11,
            fontweight=600,
            bbox={"fc": "white", "ec": "none", "pad": 1.5},
        )
    ax.axvline(0, color=FAINT, lw=1)
    ax.set_yticks(range(len(effects))[::-1], [e.name for e in effects])
    ax.set_ylim(-0.6, len(effects) - 0.4)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    bare(ax, x=True)


# Eight pale grounds and eight stronger tones for the segments, always in the same order.
TONES = ("#6474e5", "#e06a50", "#2b9b88", "#b98a1f", "#a45bb0", "#3b8fc4", "#8a8f3a", "#c4577f")
GROUNDS = ("#d5ddff", "#ffd9c7", "#d8efe4", "#fff0c8", "#eadcf5", "#d3e9f7", "#e9ebc9", "#fadbe6")


def apart(ax, texts, rounds: int = 200, gap: float = 3.0) -> None:
    """Moves labels up or down until none of them covers another one."""
    ax.figure.canvas.draw()
    pen = ax.figure.canvas.get_renderer()
    box = np.array([[b.x0, b.x1, b.y0, b.y1] for b in (t.get_window_extent(pen) for t in texts)])
    move = np.zeros(len(texts))
    for _ in range(rounds):
        quiet = True
        for i in range(len(texts)):
            for j in range(i):
                if min(box[i, 1], box[j, 1]) - max(box[i, 0], box[j, 0]) <= 0:
                    continue
                up, down = (i, j) if box[i, 2:].sum() + 2 * move[i] >= box[j, 2:].sum() + 2 * move[j] else (j, i)
                cover = box[down, 3] + move[down] + gap - box[up, 2] - move[up]
                if cover > 0.1:
                    move[up] += cover / 2
                    move[down] -= cover / 2
                    quiet = False
        if quiet:
            break
    back = ax.transData.inverted()
    for t, m in zip(texts, move, strict=True):
        x, y = ax.transData.transform(t.xy)
        t.xy = tuple(back.transform((x, y + m)))
        t.set_position(t.xy)


def network(
    ax, xy: np.ndarray, links: np.ndarray, size: np.ndarray, colour, line=FAINT, width: float = 0.5, alpha: float = 0.35
) -> None:
    """Films as dots and their links as thin lines."""
    ends = xy[links[:, :2].astype(int)]
    ax.add_collection(LineCollection(ends, colors=line, linewidths=width, alpha=alpha, zorder=1))
    ax.scatter(xy[:, 0], xy[:, 1], s=size, c=colour, edgecolors="white", linewidths=0.6, zorder=2)
    ax.axis("off")
