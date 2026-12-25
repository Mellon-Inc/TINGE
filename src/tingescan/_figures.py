"""Figures of a scan and of the time left."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.dates import (
    DAILY,
    HOURLY,
    MINUTELY,
    MONTHLY,
    SECONDLY,
    AutoDateLocator,
    ConciseDateFormatter,
    date2num,
)
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, MaxNLocator
from numpy.typing import NDArray

from tingescan.scan import _after_a_pause

if TYPE_CHECKING:
    from tingescan.experimental import TimeLeft
    from tingescan.scan import Scan

INK, SUB, FAINT, GRID = "#191919", "#666666", "#c9c9c9", "#e8e8e8"
RED, BLUE, PALE = "#e2484f", "#257de0", "#9a9a9a"
# Distance from usual: 1 is the edge. Darker all the way, so that it can be read without telling
# hues apart. A line on white needs more contrast than a patch while it is usual.
ENDS, TICKS = (0.5, 50.0), (1, 2, 5, 10, 20, 50)
_OUT = [(0.2, "#f9b58a"), (0.36, "#f47d5a"), (0.55, "#e2484f"), (0.78, "#a81f5c"), (1.0, "#4d1150")]
HEAT = LinearSegmentedColormap.from_list("tinge", [(0, "#f3f4f5"), (0.15, "#f6ece4"), *_OUT], 512)
LINE = LinearSegmentedColormap.from_list(
    "tinge_line", [(0, "#a6a6a6"), (0.15, "#a6a6a6"), *_OUT], 512
)
TINT = "#fdf1e8"  # behind a signal since its change began
PREDICTED = "what the others predict"
MARKS: dict[str, dict[str, Any]] = {  # the lines of the figures, by their names in the legend
    "change begins": {"color": INK, "lw": 1.8},
    "first move": {"color": PALE, "lw": 1.8},
    "end of usual": {"color": INK, "lw": 0.9, "ls": (0, (4, 3))},
    PREDICTED: {"color": BLUE, "lw": 1.0},
}
WIDTH = 11.0  # inches
MAX_ROWS = 40  # sensors in one overview
CLOSE = 1 / 6  # a change that takes less of the time axis than this is shown again close up
GAP = 3.0  # a pause longer than this many usual intervals is left blank
FONTS = ("Inter", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans")
# sensor names may be in Japanese, Chinese or Korean, which the fonts above lack
CJK_FONTS = (
    *("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic", "Meiryo"),
    *("IPAexGothic", "IPAGothic", "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC"),
    *("Noto Sans SC", "WenQuanYi Zen Hei", "Apple SD Gothic Neo", "Malgun Gothic"),
    *("Noto Sans CJK KR", "Noto Sans KR"),
)


@cache
def _installed() -> frozenset[str]:
    return frozenset(f.name for f in font_manager.fontManager.ttflist)


def _fonts(texts: Sequence[str]) -> tuple[list[str], str]:
    """Font families that cover ``texts``, and the weight for emphasis they all have."""
    have = _installed()
    latin = next((f for f in FONTS if f in have), "DejaVu Sans")
    if any(ord(c) > 0x2E7F for t in texts for c in t):
        return [latin, *(f for f in CJK_FONTS if f in have)], "bold"
    return [latin], "semibold" if latin in ("Inter", "Helvetica Neue") else "bold"


@contextmanager
def _style(*texts: str | None) -> Iterator[str]:
    """Set the look of a figure that shows ``texts``; gives the font weight for emphasis."""
    families, strong = _fonts([t for t in texts if t])
    spines = {f"axes.spines.{side}": False for side in ("top", "right", "left", "bottom")}
    style: dict[str, Any] = {
        "font.family": families,
        "font.size": 10.5,
        "axes.unicode_minus": False,
        "text.parse_math": False,  # a name may hold dollar signs
        "text.usetex": False,
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "axes.facecolor": "white",
        "xtick.color": SUB,
        "ytick.color": SUB,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.facecolor": "white",
        "figure.dpi": 170,
        "savefig.dpi": "figure",
        "savefig.facecolor": "white",
        **spines,
    }
    # Load the backend first: the one of notebooks turns interactive mode on as it loads, and
    # rc_context would turn it off again, so that later plots of the user would not appear.
    plt.draw_if_interactive()
    with mpl.rc_context(style):
        yield strong


def _finish(fig: Figure) -> Figure:
    """Let pyplot forget the figure unless a window can show it.

    Notebooks display the returned figure; without this they would show it
    twice, and scripts that save many figures would keep them all in memory.
    """
    if getattr(type(fig.canvas), "required_interactive_framework", None) is None:
        plt.close(fig)
    return fig


# ------------------------------------------------------------------------ parts


def _width(fig: Figure, text: str, **font: Any) -> float:
    """Width of ``text`` in inches."""
    drawn = fig.text(0, 0, text, **font)
    width = drawn.get_window_extent().width / fig.dpi
    drawn.remove()
    return float(width)


def _shorten(fig: Figure, name: str, room: float, rest: str = "", **font: Any) -> str:
    """``name`` cut in the middle until ``name + rest`` is at most ``room`` inches wide.

    The ends stay, because names often differ only there.
    """
    if _width(fig, name + rest, **font) <= room:
        return name
    low, high = 8, max(len(name) - 1, 8)  # characters kept
    while low < high:
        keep = (low + high + 1) // 2
        if _width(fig, _middle(name, keep) + rest, **font) <= room:
            low = keep
        else:
            high = keep - 1
    return _middle(name, low)


def _middle(name: str, keep: int) -> str:
    return name if len(name) <= keep else f"{name[: keep - keep // 2]}…{name[-(keep // 2) :]}"


def _title(ax: Axes, text: str | None, beside: Sequence[str] = ()) -> None:
    """Write the title, short enough to leave room for the legend of the lines ``beside`` it."""
    if text:
        taken = sum(_width(ax.figure, k, fontsize=9.5) + 0.65 for k in beside)
        room = float(ax.figure.get_figwidth()) * (1 - ax.get_position().x0) - 0.15 - taken
        room -= 1.1 * bool(beside)  # the legend ends with the axes
        font: dict[str, Any] = {"fontsize": 12}
        ax.set_title(_shorten(ax.figure, text, room, **font), loc="left", pad=10, **font)


def _axis(s: Scan) -> tuple[NDArray[np.float64], float]:
    """Time of every record as Matplotlib counts it, and the usual interval between records."""
    x = _numbers(s.time)
    steps = np.diff(x[s.n_earlier :])
    steps = steps[steps > 0]
    return x, float(np.median(steps)) if steps.size else 1.0


def _number(time: Any) -> float:
    return float(_numbers(np.asarray(time)))


def _numbers(time: NDArray[Any]) -> NDArray[np.float64]:
    return np.asarray(date2num(time) if time.dtype.kind == "M" else time, dtype=np.float64)


def _views(
    s: Scan, x: NDArray[np.float64], per: float, began: float | None
) -> list[tuple[float, float]]:
    """The time to show: all of it, and what is around the beginning if that would be a sliver."""
    start, end = float(x[s.n_earlier]), float(x[-1] + per)
    if began is None or end - began > CLOSE * (end - start):
        return [(start, end)]
    near = end - max(3 * (end - began), 24 * per)
    return [(start, end), (near, end)] if near > (start + end) / 2 else [(start, end)]


def _time_axis(ax: Axes, s: Scan, view: tuple[float, float], n_views: int) -> None:
    ax.set_xlim(*view)
    if s.time.dtype.kind == "M":
        ax.xaxis_date()
        locator = AutoDateLocator(minticks=3, maxticks=9 if n_views == 1 else 5)
        for unit, whole in (
            (MONTHLY, 12),
            (DAILY, 31),
            (HOURLY, 24),
            (MINUTELY, 60),
            (SECONDLY, 60),
        ):
            # a step of one whole larger unit: without it a few spans have no step to take
            locator.intervald[unit] = [*locator.intervald[unit], whole]
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(8 if n_views == 1 else 4))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}"))
        ax.set_xlabel(
            {"records": "record", "rows": "row", "time units": "time"}.get(s.unit, s.unit)
        )


def _strokes(
    s: Scan,
    j: int,
    x: NDArray[np.float64],
    per: float,
    view: tuple[float, float],
    n: int,
    read: NDArray[np.float64],
    other: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """The signal of sensor ``j`` in ``view``: a line that shows the extremes of ``n`` stretches.

    ``read`` is when every record looked at the signal. ``other`` is drawn in its place: one
    value for every row of a long table. Gives the time and value of its points, NaN where the
    line is broken, and the record that tells most about each, -1 for none.
    """
    low, high, time = s._signal
    if time is None:
        until = np.minimum(np.append(x[1:], x[-1] + per) - x, per)
        pieces = len(low) // len(x)
        t = (x[:, None] + until[:, None] * (np.arange(pieces) + 0.5) / pieces).ravel()
        broken = np.append(False, np.diff(t) > GAP * per)
    else:
        t, broken = _numbers(time), _after_a_pause(time)
    record = np.searchsorted(read[s.n_earlier :], t, side="right") - 1 + s.n_earlier
    # the last record before a pause, or before the end, tells about what follows it for a while
    record[(record < s.n_usual) | (t > x[record] + (GAP + 1) * per)] = -1
    width = (view[1] - view[0]) / n
    # one more on either side, so that the line runs to the edges
    inside = slice(*(np.searchsorted(t, [view[0], view[1]]) + [-1, 1]).clip(0, len(t)))
    t, record, broken = t[inside], record[inside], broken[inside]
    lo, hi = (low[:, j], high[:, j]) if other is None else (other, other)
    lo, hi = lo[inside].astype(np.float64), hi[inside].astype(np.float64)
    if not len(t):
        return t, t, record
    place = np.floor((t - view[0]) / width)
    first = np.flatnonzero(np.append(True, (np.diff(place) > 0) | broken[1:]))
    lo, hi = np.minimum.reduceat(lo, first), np.maximum.reduceat(hi, first)
    # down one stretch and up the next, so that nothing but the signal is drawn
    odd = np.arange(len(first)) % 2 == 1
    y = np.stack([np.where(odd, hi, lo), np.where(odd, lo, hi)], axis=1)
    at = np.flatnonzero(broken[first])
    y = np.insert(y, at, np.nan, axis=0).ravel()
    t = np.insert(t[first], at, t[first][at]).repeat(2)
    return t, y, np.insert(record[first], at, -1).repeat(2)


def _draw_signal(
    ax: Axes,
    points: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]],
    distance: NDArray[np.float64],
    lw: float,
) -> None:
    """Draw a signal: grey while it is learned or usual, then coloured by ``distance``."""
    t, y, record = points
    value = np.where(record >= 0, distance[record], 0.0)[1:]
    line = np.stack([t, y], axis=1)
    ax.add_collection(
        LineCollection(
            np.stack([line[:-1], line[1:]], axis=1),
            array=value,
            cmap=LINE,
            norm=LogNorm(*ENDS, clip=True),
            linewidths=lw,
            capstyle="round",
            rasterized=True,
            gid="signal",
            zorder=2.0,
        ),
        autolim=False,
    )


def _reach(s: Scan, j: int) -> tuple[float, float]:
    """The lowest and the highest value to draw: all but wild outliers, which are cut off."""
    low, high = s._signal.low[:, j], s._signal.high[:, j]
    a, b = float(np.quantile(low, 0.002)), float(np.quantile(high, 0.998))
    room = 0.5 * (b - a)
    a, b = max(float(low.min()), a - room), min(float(high.max()), b + room)
    return (a, b) if b > a else (a - 0.5, b + 0.5)


def _cells(
    ax: Axes, M: NDArray[np.float64], x: NDArray[np.float64], per: float, end: float
) -> None:
    """Colour every record (columns of ``M``) from its time to the next; long pauses stay blank."""
    after = np.append(x[1:], max(end, x[-1] + per))
    pause = after - x > (GAP + 1) * per
    pause[-1] = False
    left = np.concatenate([x, x[pause] + per])
    columns = np.concatenate([M, np.full((len(M), int(pause.sum())), np.nan)], axis=1)
    order = np.argsort(left, kind="stable")
    ax.pcolormesh(
        np.append(left[order], after[-1]),
        np.arange(len(M) + 1),
        np.ma.masked_invalid(columns[:, order]),
        cmap=HEAT,
        norm=LogNorm(*ENDS, clip=True),  # a distance can be 0
        rasterized=True,
    )
    for y in range(1, len(M)):
        ax.axhline(y, color="white", lw=2)
    ax.set_ylim(len(M), 0)


def _usual_line(ax: Axes, s: Scan, x: NDArray[np.float64]) -> None:
    if _end_of_usual(s, x):
        ax.axvline(x[s.n_usual], gid="end of usual", **MARKS["end of usual"])


def _end_of_usual(s: Scan, x: NDArray[np.float64]) -> list[str]:
    return ["end of usual"] if s.n_earlier < s.n_usual < len(x) else []


def _legend(fig: Figure, lines: Sequence[str], right: float, top: float) -> None:
    """What the lines mean, above the axes, and the colour scale, to the right of them."""
    h = fig.get_figheight()
    lift = 0.24 if any(ax.texts for ax in fig.axes) else 0.06  # over "close-up"
    if lines:
        fig.legend(
            [plt.Line2D([], [], **MARKS[k]) for k in lines],
            lines,
            loc="lower right",
            bbox_to_anchor=(right, 1 - (top - lift) / h),
            ncol=len(lines),
            frameon=False,
            fontsize=9.5,
            labelcolor=SUB,
            handlelength=1.6,
            columnspacing=1.6,
            borderaxespad=0,
        )
    tall = min(2.4, h - top - 0.6)
    ax = fig.add_axes((right + 0.02, 1 - (top + tall) / h, 0.012, tall / h))
    bar = fig.colorbar(plt.cm.ScalarMappable(LogNorm(*ENDS), HEAT), cax=ax)
    bar.set_ticks(TICKS, labels=[f"{v}x" for v in TICKS], fontsize=9)
    bar.minorticks_off()
    bar.outline.set_visible(False)
    bar.set_label("distance from usual", fontsize=9.5, color=SUB)


def _mark(ax: Axes, x: float, row: int, kind: str = "change begins") -> None:
    look = MARKS[kind]  # the name is also that of the line in an SVG
    edge = [withStroke(linewidth=look["lw"] + 2, foreground="white")]
    ax.plot([x, x], [row + 0.05, row + 0.95], path_effects=edge, gid=kind, **look)


def _row_names(fig: Figure, names: Sequence[str], strong: str) -> tuple[list[str], float]:
    """The names of the rows, shortened if need be, and the left margin that fits them."""
    font: dict[str, Any] = {"fontsize": 11, "weight": strong}
    short = [_shorten(fig, n, 0.3 * WIDTH, **font) for n in names]
    widest = max(_width(fig, n, **font) for n in short)
    return short, max(0.13, (widest + 0.25) / WIDTH)


# ---------------------------------------------------------------------- figures


def _columns(
    s: Scan, views: Sequence[tuple[float, float]], height: float, rows: Sequence[float]
) -> tuple[Figure, NDArray[Any]]:
    """Axes for every view of the time axis, side by side; ``rows`` are their relative heights."""
    fig, axes = plt.subplots(
        len(rows), len(views), figsize=(WIDTH, height), height_ratios=rows, squeeze=False
    )
    for col, view in enumerate(views):
        for ax in axes[:, col]:
            _time_axis(ax, s, view, len(views))
        for ax in axes[:-1, col]:
            ax.tick_params(labelbottom=False)
            ax.set_xlabel("")
            ax.xaxis.get_offset_text().set_visible(False)
    if len(views) > 1:
        close: dict[str, Any] = {"va": "bottom", "fontsize": 9.5, "color": SUB}
        axes[0, 1].text(0, 1.0, "close-up", transform=axes[0, 1].transAxes, **close)
    return fig, axes


def overview(s: Scan, title: str | None = None) -> Figure:
    """Which sensors changed, and from where on in their signals?"""
    show = list(range(len(s.names)))
    if len(show) > MAX_ROWS:
        show = sorted(s._order[:MAX_ROWS])
    with _style(*s.names, s.unit, title) as strong:
        x, per = _axis(s)
        since = {j: _number(s._when(i)) for j, i in s._first_out.items()}
        begun = [[_number(s._when(i)) for i in out] for out in s._all_out]
        views = _views(s, x, per, min(since.values(), default=None))
        top, right = 0.45 + 0.35 * bool(title), 0.9
        h = top + 0.7 + (0.72 if len(show) <= 12 else 0.62) * len(show)
        fig, (axes,) = _columns(s, views, h, [1.0])
        names, left = _row_names(fig, [s.names[j] for j in show], strong)
        fig.subplots_adjust(left=left, right=right, top=1 - top / h, bottom=0.7 / h, wspace=0.05)
        for ax, view in zip(axes, views, strict=True):
            n = int(ax.get_position().width * WIDTH * 170 / 1.5)
            ax.set_ylim(len(show), 0)
            ax.set_yticks([])
            for y in range(1, len(show)):
                ax.axhline(y, color=GRID, lw=0.7)
            _usual_line(ax, s, x)
            for row, j in enumerate(show):
                if j in since:
                    where = (since[j], row), view[1] - since[j], 1
                    ax.add_patch(Rectangle(*where, color=TINT, lw=0, zorder=0))
                t, y, record = _strokes(s, j, x, per, view, n, _numbers(s._read_at))
                low, high = _reach(s, j)
                y = row + 0.9 - 0.8 * (y.clip(low, high) - low) / (high - low)
                _draw_signal(ax, (t, y, record), s._drawn[:, j], 1.0)
                for at in begun[j]:
                    if at >= view[0]:
                        _mark(ax, at, row)
                if (at := s._first_moves.get(j)) is not None and x[at] >= view[0]:
                    _mark(ax, x[at], row, "first move")
        axes[0].set_yticks(np.arange(len(show)) + 0.5, names, fontsize=11)
        for j, label in zip(show, axes[0].get_yticklabels(), strict=True):
            label.set_color(INK if j in s._listed else SUB)
            label.set_fontweight(strong if j in s._listed else "normal")
        if len(show) < len(s.names):
            few: dict[str, Any] = {"va": "bottom", "fontsize": 9.5, "color": SUB}
            text = f"{len(show)} of {len(s.names)} sensors"
            axes[0].text(0, 1.0, text, transform=axes[0].transAxes, **few)
        lines = {"change begins": any(begun), "first move": s._first_moves}
        shown = [k for k, there in lines.items() if there] + _end_of_usual(s, x)
        _title(axes[0], title, beside=shown)
        _legend(fig, shown, right, top)
        return _finish(fig)


def sensor(s: Scan, j: int, title: str | None = None) -> Figure:
    """Where in its signal did this sensor change, and what, seen from every angle?"""
    n_angles = len(s.angles)
    begun = [s._angle_beginnings(j, a) for a in range(n_angles)]
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        top, right, height, tall = 0.6, 0.9, 0.43 * n_angles, 2.0
        h = top + 0.8 + height + tall
        x, per = _axis(s)
        e = s.n_earlier
        since = _number(s._when(s._first_out[j])) if j in s._first_out else None
        views = _views(s, x, per, since)
        fig, axes = _columns(s, views, h, [tall, height])
        angles, left = _row_names(fig, s.angles, strong)
        fig.subplots_adjust(
            left=left, right=right, top=1 - top / h, bottom=0.7 / h, hspace=0.06, wspace=0.05
        )
        low, high = _reach(s, j)
        # worth a line only where the sensor has left it
        left_them = "relation" in s.angles and bool(begun[s.angles.index("relation")])
        expected = s._expected(j) if since is not None and left_them else None
        read_at = _numbers(s._read_at)
        for (up, ax), view in zip(axes.T, views, strict=True):
            n = int(ax.get_position().width * WIDTH * 170 / 1.5)
            up.set_ylim(low - 0.04 * (high - low), high + 0.04 * (high - low))
            if expected is not None:
                up.plot(*_strokes(s, j, x, per, view, n, read_at, expected)[:2], **MARKS[PREDICTED])
            _draw_signal(up, _strokes(s, j, x, per, view, n, read_at), s._drawn[:, j], 1.0)
            if since is not None:
                up.axvspan(since, view[1], color=TINT, lw=0, zorder=0)
                up.axvline(since, gid="change begins", **MARKS["change begins"])
            if j in s._first_moves:
                up.axvline(x[s._first_moves[j]], gid="first move", **MARKS["first move"])
            up.grid(axis="y", color=GRID, lw=0.7)
            up.set_axisbelow(True)
            _usual_line(up, s, x)
            _cells(ax, s.distance[e:, j].T, read_at[e:], per, view[1])
            ax.set_xlim(*view)
            ax.set_yticks([])
            _usual_line(ax, s, x)
            for a in range(n_angles):
                for i in begun[a]:
                    if (at := _number(s._when(i))) >= view[0]:
                        _mark(ax, at, a)
        for up in axes[0, 1:]:
            up.tick_params(labelleft=False)
        axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.12g}"))
        axes[1, 0].set_yticks(np.arange(n_angles) + 0.5, angles, color=INK, fontsize=11)
        lines = {
            "change begins": since is not None or any(begun),
            "first move": j in s._first_moves,
            PREDICTED: expected is not None,
        }
        shown = [k for k, there in lines.items() if there] + _end_of_usual(s, x)
        _title(axes[0, 0], title or s.names[j], beside=shown)
        _legend(fig, shown, right, top)
        return _finish(fig)


def compare(s: Scan, j: int, angle: str, title: str | None = None) -> Figure:
    """What does the change look like? Usual records against the latest ones."""
    v = s.features[angle][:, j]
    recent = min(max(s.hold // 4, 5), len(v) - s.n_earlier)
    usual, now = v[s.n_usual // 8 : s.n_usual], v[-recent:]
    name, a = s.names[j], s.angles.index(angle)
    changed = float(np.median(s.distance[-recent:, j, a])) > 1.0
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14)
        if angle in s.frequencies:
            _compare_frequencies(ax, s, j, angle, usual, now, changed, strong)
        else:
            unlog = {"spread": "variation (std)", "spikes": "kurtosis"}
            if s._related is not None:
                unlog["relation"] = "distance from what the others predict (usual std)"
                unlog["moves"] = "moves for no known reason (std of usual moves)"
            part, label, logs = 0, unlog.get(angle, angle), angle in unlog
            if angle in s._own:  # the part that the title names
                part, _ = s._own_moved(j, angle, s._shown_in(None, True))
                label = f"{angle} {s._own[angle].labels[j][part]}".strip()
                logs = s._own[angle].logs[part]
            before, after = (np.exp(q[:, part]) if logs else q[:, part] for q in (usual, now))
            bins = np.histogram_bin_edges(np.concatenate([before, after]), 40)
            ax.hist(before, bins, density=True, color=FAINT, label="usual")
            ax.hist(after, bins, density=True, color=RED, alpha=0.8, label="now")
            ax.set_xlabel(_shorten(fig, label, 0.85 * WIDTH, fontsize=10.5))
            ax.set_ylabel("share of records")
            ax.set_yticks([])
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.margins(y=0.12)
        ax.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=2,
            borderaxespad=0,
            labelcolor=SUB,
        )
        words = [t.get_text() for t in ax.get_legend().get_texts()]
        _title(ax, title or f"{name}: {angle}", beside=words)
        return _finish(fig)


def replay(s: Scan, j: int, angle: str, title: str | None = None) -> Figure:
    """Is it rare? After usual against pieces of usual, each forgotten and then seen as new."""
    pieces, now = s._replayed(j, angle)
    most = max(float(np.nanmax(p)) for p in [*pieces, now])
    bottom = 0.1  # closer than this is all the same
    with _style(*s.names, *s.angles, title):
        fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.88, bottom=0.14)
        for i, p in enumerate(pieces):
            label = f"{len(pieces)} pieces of usual, each seen as new" if i == 0 else None
            ax.plot(
                np.arange(1, len(p) + 1),
                p.clip(bottom),
                color=FAINT,
                lw=1.2,
                marker=_dot(p),
                label=label,
            )
        x = np.arange(1, len(now) + 1)
        ax.plot(x, now.clip(bottom), color=RED, lw=2, marker=_dot(now), label="after usual")
        ax.axhline(1, color=INK, lw=0.9, ls=(0, (4, 3)))
        ax.set_yscale("log")
        ax.set_ylim(bottom, 1.4 * max(most, 1.5))
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}x"))
        ax.set_xlim(1, max(2, len(now), *(len(p) for p in pieces)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}"))
        ax.set_xlabel("records since the start")
        ax.set_ylabel("distance from usual")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.01),
            ncol=2,
            borderaxespad=0,
            labelcolor=SUB,
        )
        words = [t.get_text() for t in ax.get_legend().get_texts()]
        _title(ax, title or f"{s.names[j]}: {angle}", beside=words)
        return _finish(fig)


def _dot(line: NDArray[np.float64]) -> str:
    return "o" if len(line) == 1 else ""


def _compare_frequencies(
    ax: Axes,
    s: Scan,
    j: int,
    angle: str,
    usual: NDArray[np.float64],
    now: NDArray[np.float64],
    changed: bool,
    strong: str,
) -> None:
    f = s.frequencies[angle]
    low, high = np.exp(np.quantile(usual, [0.05, 0.95], axis=0))
    latest = np.exp(np.median(now, axis=0))
    ax.fill_between(f, low, high, color=FAINT, alpha=0.6, lw=0, label="usual (middle 90%)")
    ax.plot(f, latest, color=RED, lw=1.6, label="now")
    ax.set_xlabel("Hz" if s._settings["fs"] else "cycles per sample")
    ax.set_ylabel("strength of pulsing" if angle == "rhythm" else "share of energy")
    ax.set_xlim(f[0], f[-1])
    if angle == "spectrum":
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain = FuncFormatter(lambda v, _: f"{v:,.10g}")
        ax.xaxis.set_major_formatter(plain)
        ax.yaxis.set_major_formatter(plain)
        ax.minorticks_off()
    if changed:
        top, ratio = s._peak_now(j, angle)
        right = top < len(f) / 2
        ax.plot(f[top], latest[top], "o", color=RED, ms=8, mec="white", mew=1.5, clip_on=False)
        ax.annotate(
            f"{s._peak_name(angle, top)}, {_ratio(ratio)} usual",
            (f[top], latest[top]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="left" if right else "right",
            fontsize=10.5,
            weight=strong,
            va="bottom",
            bbox={"fc": "white", "ec": "none", "pad": 1.5, "alpha": 0.8},
        )


def _ratio(r: float) -> str:
    return f"{r:.0f}x" if r >= 10 else f"{r:.1f}x" if r >= 1 else f"{r:.2g}x"


def time_left(t: TimeLeft, s: Scan | None = None, title: str | None = None) -> Figure:
    """How far is the next event? Past runs lined up at theirs, and the machine as it is now."""
    from tingescan.experimental import CAP, MIN_RUNS

    def height(axis: Any) -> Any:
        return np.clip(axis / CAP + 1.0, 0.0, 1.0)

    unit = t.unit_
    with _style(unit, title):
        fig, ax = plt.subplots(figsize=(WIDTH, 5.0))
        fig.subplots_adjust(left=0.1, right=0.97, top=0.88, bottom=0.12)
        for i, (r, places) in enumerate(zip(t._left, t._places, strict=True)):
            label = f"{t.n_runs_} past run{'s' * (t.n_runs_ != 1)}" if i == 0 else None
            ax.plot(-r, height(places[:, 0]), color=FAINT, lw=1, zorder=1, label=label)
        ax.axvline(0, color=INK, lw=1)
        ax.text(
            0,
            1.01,
            "event",
            transform=ax.get_xaxis_transform(),
            ha="right",
            va="bottom",
        )
        start = -max(float(r[0]) for r in t._left)
        if s is not None:
            p = t.predict(s)
            y = height(t._place(t._checked(s))[:, 0])
            now = -(p.mid if p.n_runs >= MIN_RUNS else p.similar[0][1])
            ax.plot(
                now + t._elapsed(s, s.time[-1]),
                y,
                color=BLUE,
                lw=2.2,
                zorder=3,
                label="this machine",
            )
            if p.n_runs >= MIN_RUNS:
                name = p.range.split(" range")[0] + " range of the time left"
                name += "" if p.clear else " (too early to say)"
                ax.plot(
                    [-p.high, -p.low],
                    [y[-1]] * 2,
                    color=RED,
                    lw=3,
                    zorder=4,
                    solid_capstyle="round",
                    label=name,
                )
            ax.plot(now, y[-1], "o", color=BLUE, ms=9, mec="white", mew=2, zorder=5)
        ax.set_xlim(start, -0.02 * start)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(f"{unit} before the event")
        ax.set_yticks([float(height(t._usual_axis)), 1], ["usual", "event"])
        ax.set_ylabel("how close it looks")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):,.10g}"))
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.95), labelcolor=SUB)
        _title(ax, title)
        return _finish(fig)
