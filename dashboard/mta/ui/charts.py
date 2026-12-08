"""Theme-aware Matplotlib charts embedded in Qt, with hover tooltips.

A ``Chart`` stores a *renderer* ``fn(fig, theme, hover)``; it is re-run
whenever data or theme changes, so charts always match the active theme.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import matplotlib

matplotlib.use("QtAgg")
import numpy as np
from matplotlib import rcParams
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PySide6.QtCore import QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QSizePolicy, QToolTip, QVBoxLayout, QWidget

from .theme import Theme, themes

rcParams["font.family"] = ["Segoe UI", "DejaVu Sans", "sans-serif"]
rcParams["font.size"] = 9
rcParams["axes.titlesize"] = 10
rcParams["svg.fonttype"] = "none"


class Hover:
    """Collects (artist, tooltip) pairs for the current render."""

    def __init__(self) -> None:
        self.items: list = []

    def add(self, artist, text: str) -> None:
        self.items.append((artist, text))

    def clear(self) -> None:
        self.items.clear()


Renderer = Callable[[Figure, Theme, Hover], None]


class Chart(QWidget):
    def __init__(self, renderer: Optional[Renderer] = None, height: int = 280, parent=None):
        super().__init__(parent)
        self.fig = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(height)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)
        self._renderer = renderer
        self._hover = Hover()
        self._last_tip = None
        self._dirty = True
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("figure_leave_event", lambda _e: QToolTip.hideText())
        themes.changed.connect(self.redraw)
        self._pending = QTimer(self, singleShot=True, interval=0)
        self._pending.timeout.connect(self._draw_now)
        if renderer:
            self.redraw()

    def set_renderer(self, renderer: Optional[Renderer]) -> None:
        self._renderer = renderer
        self.redraw()

    def redraw(self, *_) -> None:
        self._pending.start()

    def showEvent(self, event) -> None:  # draw deferred renders once visible
        super().showEvent(event)
        if self._dirty:
            self._pending.start()

    def _draw_now(self) -> None:
        if not self.isVisible():
            self._dirty = True
            return
        self._dirty = False
        t = themes.theme
        self.fig.clear()
        self.fig.set_facecolor(t.surface)
        self.canvas.setStyleSheet(f"background:{t.surface}; border:none;")
        self._hover.clear()
        if self._renderer is None:
            message(self.fig, t, "No data")
        else:
            try:
                self._renderer(self.fig, t, self._hover)
            except Exception as exc:  # never crash the UI because of a chart
                self.fig.clear()
                message(self.fig, t, f"Chart unavailable: {exc}")
        self.canvas.draw_idle()

    def _on_motion(self, event) -> None:
        if event.inaxes is None:
            if self._last_tip:
                QToolTip.hideText()
                self._last_tip = None
            return
        for artist, text in self._hover.items:
            try:
                hit, _ = artist.contains(event)
            except Exception:
                continue
            if hit:
                if text != self._last_tip:
                    QToolTip.showText(QCursor.pos(), text, self)
                    self._last_tip = text
                return
        if self._last_tip:
            QToolTip.hideText()
            self._last_tip = None


# ---------------------------------------------------------------------------
# styling helpers
# ---------------------------------------------------------------------------
def message(fig: Figure, t: Theme, text: str) -> None:
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    ax.text(0.5, 0.5, text, ha="center", va="center", color=t.text_muted, fontsize=10,
            transform=ax.transAxes, wrap=True)


def style(ax, t: Theme, grid: Optional[str] = "y") -> None:
    ax.set_facecolor(t.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t.border)
        ax.spines[side].set_linewidth(1)
    if grid == "x":
        ax.spines["left"].set_visible(False)
    ax.tick_params(colors=t.text_muted, labelsize=8.5, length=0, pad=6)
    ax.xaxis.label.set_color(t.text_muted)
    ax.yaxis.label.set_color(t.text_muted)
    ax.title.set_color(t.text)
    if grid:
        ax.grid(axis=grid, color=t.grid, linewidth=1, linestyle="-")
        ax.set_axisbelow(True)


def compact(v: float, _pos=None) -> str:
    v = float(v)
    if abs(v) >= 1_000_000:
        return f"{v / 1e6:.1f}M"
    if abs(v) >= 10_000:
        return f"{v / 1e3:.0f}K"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if v == int(v):
        return f"{int(v)}"
    return f"{v:.2f}"


def legend(ax, t: Theme, loc="upper right", ncol=1, **kw) -> None:
    lg = ax.legend(loc=loc, ncol=ncol, frameon=False, fontsize=8.5, handlelength=1,
                   handleheight=1, borderaxespad=0.2, **kw)
    for txt in lg.get_texts():
        txt.set_color(t.text_muted)


# ---------------------------------------------------------------------------
# chart forms
# ---------------------------------------------------------------------------
def hbar(ax, t: Theme, hover: Hover, labels: Sequence[str], values: Sequence[float],
         color: str, fmt: Callable[[float], str] = compact,
         tips: Optional[Sequence[str]] = None) -> None:
    style(ax, t, grid="x")
    y = np.arange(len(labels))
    bars = ax.barh(y, values, height=0.62, color=color, edgecolor=t.surface, linewidth=0)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.tick_params(axis="y", colors=t.text, labelsize=8.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt(v)))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    vmax = max(values) if len(values) else 1
    ax.set_xlim(0, vmax * 1.14)
    # label the leader only; the axis + tooltips carry the rest
    if len(values):
        ax.text(values[0] + vmax * 0.01, 0, fmt(values[0]), va="center", ha="left",
                color=t.text, fontsize=8.5)
    for i, b in enumerate(bars):
        hover.add(b, tips[i] if tips else f"{labels[i]}: {fmt(values[i])}")


def grouped_bars(ax, t: Theme, hover: Hover, categories: Sequence[str],
                 series: Sequence[tuple], fmt: Callable[[float], str] = compact,
                 label_values: bool = True, ylim: Optional[tuple] = None,
                 legend_loc: str = "upper right") -> None:
    """series: [(name, values, color), ...]"""
    style(ax, t, grid="y")
    n = len(series)
    x = np.arange(len(categories))
    width = min(0.8 / max(n, 1), 0.34)
    for i, (name, vals, color) in enumerate(series):
        offs = x + (i - (n - 1) / 2) * width
        bars = ax.bar(offs, vals, width=width * 0.92, color=color, label=name, linewidth=0)
        for j, b in enumerate(bars):
            hover.add(b, f"{categories[j]} · {name}: {fmt(vals[j])}")
            if label_values:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt(vals[j]),
                        ha="center", va="bottom", fontsize=7.5, color=t.text_muted)
    ax.set_xticks(x, categories)
    ax.tick_params(axis="x", colors=t.text)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: fmt(v)))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if ylim:
        ax.set_ylim(*ylim)
        if ylim[1] <= 1.3:
            from matplotlib.ticker import MultipleLocator
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
    else:
        top = max((max(v) for _, v, _ in series if len(v)), default=1)
        ax.set_ylim(0, top * (1.28 if n > 1 else 1.15))
    if n > 1:
        legend(ax, t, loc=legend_loc, ncol=n)


def donut(ax, t: Theme, hover: Hover, labels: Sequence[str], values: Sequence[float],
          colors: Sequence[str], center: str = "", center_sub: str = "") -> None:
    total = float(sum(values)) or 1.0
    wedges, _ = ax.pie(values, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.32, edgecolor=t.surface, linewidth=2))
    ax.set_aspect("equal")
    ax.text(0, 0.08, center, ha="center", va="center", fontsize=15, fontweight="bold", color=t.text)
    ax.text(0, -0.16, center_sub, ha="center", va="center", fontsize=8.5, color=t.text_muted)
    for w, lab, v in zip(wedges, labels, values):
        hover.add(w, f"{lab}: {int(v):,} ({v / total:.1%})")
    ax.legend(wedges, [f"{l}  {v / total:.1%}" for l, v in zip(labels, values)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=8.5,
              handlelength=1, handleheight=1, labelcolor=t.text_muted)


def stacked_100(ax, t: Theme, hover: Hover, groups: Sequence[str], parts: Sequence[tuple]) -> None:
    """Horizontal 100 % stacked bars. parts: [(name, shares, color), ...]"""
    style(ax, t, grid=None)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    y = np.arange(len(groups))
    left = np.zeros(len(groups))
    for name, shares, color in parts:
        shares = np.asarray(shares, dtype=float)
        bars = ax.barh(y, shares, left=left, height=0.5, color=color, label=name,
                       edgecolor=t.surface, linewidth=2)
        for j, b in enumerate(bars):
            hover.add(b, f"{groups[j]} · {name}: {shares[j]:.1%}")
            if shares[j] >= 0.08:
                ax.text(left[j] + shares[j] / 2, y[j], f"{shares[j]:.0%}", ha="center",
                        va="center", fontsize=8.5, color="#FFFFFF", fontweight="bold")
        left += shares
    ax.set_yticks(y, groups)
    ax.invert_yaxis()
    ax.tick_params(axis="y", colors=t.text)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0%}"))
    legend(ax, t, loc="lower center", ncol=len(parts), bbox_to_anchor=(0.5, 1.0))


def heatmap(ax, t: Theme, hover: Hover, matrix: np.ndarray, rows: Sequence[str],
            cols: Sequence[str], annot: Optional[np.ndarray] = None,
            xlabel: str = "", ylabel: str = "", tip: Optional[Callable] = None) -> None:
    cmap = LinearSegmentedColormap.from_list("seq", list(t.seq))
    vmax = matrix.max() if matrix.size and matrix.max() > 0 else 1
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(colors=t.text, length=0, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(xlabel, color=t.text_muted, labelpad=8)
    ax.set_ylabel(ylabel, color=t.text_muted, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color=t.surface, linewidth=3)
    ax.tick_params(which="minor", length=0)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = matrix[i, j]
            dark_cell = (v / vmax) > 0.5
            txt_color = ("#0B1020" if dark_cell else t.text) if t.is_dark else (
                "#FFFFFF" if dark_cell else t.text)
            label = annot[i, j] if annot is not None else f"{v:,.0f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=10, color=txt_color,
                    fontweight="bold" if i == j else "normal")
    if tip:
        # one invisible rectangle per cell for precise hover hit-testing
        from matplotlib.patches import Rectangle
        for i in range(len(rows)):
            for j in range(len(cols)):
                r = Rectangle((j - .5, i - .5), 1, 1, fill=False, linewidth=0)
                ax.add_patch(r)
                hover.add(r, tip(i, j))
    return im


def overlay_hist(ax, t: Theme, hover: Hover, series: Sequence[tuple], bins: np.ndarray,
                 xlabel: str = "") -> None:
    """series: [(name, values, color)] drawn as share-of-reviews step outlines + wash."""
    style(ax, t, grid="y")
    hists = []
    for name, vals, color in series:
        w = np.ones(len(vals)) / max(len(vals), 1)
        h, edges = np.histogram(np.clip(vals, bins[0], bins[-1]), bins=bins, weights=w)
        ax.stairs(h, edges, color=color, linewidth=2, label=name)
        ax.stairs(h, edges, color=color, alpha=0.10, fill=True)
        hists.append((name, h))
    top = max((h.max() for _, h in hists), default=0)
    for i in range(len(bins) - 1):
        # full-height invisible column per bin -> one tooltip listing every series
        r = ax.bar((bins[i] + bins[i + 1]) / 2, top * 1.05, width=bins[i + 1] - bins[i], alpha=0)
        lines = [f"{bins[i]:.0f}–{bins[i + 1]:.0f} words"]
        lines += [f"{name}: {h[i]:.1%} of reviews" for name, h in hists]
        hover.add(r[0], "\n".join(lines))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:.0%}"))
    ax.set_xlabel(xlabel)
    ax.set_xlim(bins[0], bins[-1])
    legend(ax, t, loc="upper right", ncol=1)
