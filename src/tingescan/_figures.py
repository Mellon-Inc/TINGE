"""Figures of a scan and of the time left. Each answers one question; its title is the answer."""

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
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, MaxNLocator
from numpy.typing import NDArray

from tingescan._rules import MAX_DOUBLINGS, USUAL_SIZE
from tingescan.scan import _after_a_pause, _duration, _nth, _times

if TYPE_CHECKING:
    from tingescan.experimental import TimeLeft
    from tingescan.scan import Scan

INK, SUB, FAINT, GRID = "#191919", "#666666", "#c9c9c9", "#e8e8e8"
RED, BLUE, PALE = "#e2484f", "#257de0", "#9a9a9a"
# from usual to far out, darker all the way, so that it can be read without telling hues apart
HEAT = LinearSegmentedColormap.from_list(
    "tinge", ["#f3f4f5", "#fde3cf", "#fcbf93", "#f78a63", "#e2484f", "#a81f5c", "#4d1150"], 512
)
# the same for a line on white: grey while usual, then as above
LINE = LinearSegmentedColormap.from_list(
    "tinge_line", ["#a6a6a6", "#eda37c", "#f47d5a", "#e2484f", "#a81f5c", "#4d1150"], 512
)
TINT = "#fdeee4"  # behind a signal since its change began
# the first and the last value of a colour scale, and the values written below it
SIZES = (1.0, 2.0**MAX_DOUBLINGS), (2, 3, 5, 10, 20, 50)
DISTANCES = (0.5, 50.0), (1, 2, 3, 5, 10, 20, 50)
PREDICTED = "what the others predict"
MARKS: dict[str, dict[str, Any]] = {  # the lines of the figures, by their names in the legend
    "first sign": {"color": INK, "lw": 1.0},
    "change begins": {"color": INK, "lw": 2.4},
    "first move": {"color": PALE, "lw": 2.4},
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


def _fit(fig: Figure, text: str, size: float, room: float, **font: Any) -> float:
    """The font size, ``size`` or smaller, at which ``text`` is at most ``room`` inches wide."""
    size *= min(1.0, room / _width(fig, text, fontsize=size, **font))
    # widths are not proportional to the size, and nothing is drawn smaller than 1 pt
    while size > 1 and _width(fig, text, fontsize=size, **font) > 1.001 * room:
        size *= 0.99
    return size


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


def _head(fig: Figure, name: str, rest: str, sub: str, x: float, strong: str) -> None:
    """Title (``name + rest``, the name shortened if need be) and subtitle."""
    h = fig.get_figheight()
    room = WIDTH * (1 - x) - 0.15
    title: dict[str, Any] = {"fontsize": 15, "weight": strong}
    if rest:
        rest = _shorten(fig, rest, room - _width(fig, _middle(name, 8), **title), **title)
        name = _shorten(fig, name, room, rest, **title)
    else:
        title["fontsize"] = _fit(fig, name, 15, room, weight=strong)
    fig.text(x, 1 - 0.42 / h, name + rest, **title)
    fig.text(x, 1 - 0.72 / h, sub, fontsize=_fit(fig, sub, 10.5, room), color=SUB)


def _axis(s: Scan) -> tuple[NDArray[np.float64], float]:
    """Time of every record as Matplotlib counts it, and the usual interval between records."""
    x = _numbers(s.time)
    steps = np.diff(x[s.n_earlier :])
    steps = steps[steps > 0]
    return x, float(np.median(steps)) if steps.size else 1.0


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
    read_at: NDArray[Any],
    other: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.intp]]:
    """The signal of sensor ``j`` in ``view``: a line that shows the extremes of ``n`` stretches.

    ``read_at`` is when every record looked at the signal. ``other`` is drawn in its place: one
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
    read = _numbers(read_at)
    record = np.searchsorted(read[s.n_earlier :], t, side="right") - 1 + s.n_earlier
    behind = float(np.median(x - read)) + (GAP + 1) * per  # the last record tells about the end
    record[(record < s.n_usual) | (t - read[record] > behind)] = -1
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
    size: NDArray[np.float64],
    ends: tuple[float, float],
    lw: float,
    zorder: float = 2.0,
) -> None:
    """Draw a signal: grey while it is learned or ``size`` (one per record) is 1, then coloured."""
    t, y, record = points
    value = np.where(record >= 0, size[record], 1.0)[1:]
    line = np.stack([t, y], axis=1)
    ax.add_collection(
        LineCollection(
            np.stack([line[:-1], line[1:]], axis=1),
            array=value,
            cmap=LINE,
            norm=LogNorm(1.0, ends[1], clip=True),
            linewidths=lw,
            capstyle="round",
            rasterized=True,
            gid="signal",
            zorder=zorder,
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
    ax: Axes, M: NDArray[np.float64], x: NDArray[np.float64], per: float, ends: tuple[float, float]
) -> None:
    """Colour every record (columns of ``M``) from its time to the next; long pauses stay blank."""
    after = np.append(x[1:], x[-1] + per)
    pause = after - x > GAP * per
    left = np.concatenate([x, x[pause] + per])
    columns = np.concatenate([M, np.full((len(M), int(pause.sum())), np.nan)], axis=1)
    order = np.argsort(left, kind="stable")
    ax.pcolormesh(
        np.append(left[order], x[-1] + per),
        np.arange(len(M) + 1),
        np.ma.masked_invalid(columns[:, order]),
        cmap=HEAT,
        norm=LogNorm(*ends, clip=True),  # a distance can be 0
        rasterized=True,
    )
    for y in range(1, len(M)):
        ax.axhline(y, color="white", lw=2)
    ax.set_xlim(x[0], x[-1] + per)
    ax.set_ylim(len(M), 0)


def _usual_line(ax: Axes, s: Scan, x: NDArray[np.float64]) -> None:
    if s.n_earlier < s.n_usual < len(x):
        ax.axvline(x[s.n_usual], color=INK, lw=0.9, ls=(0, (4, 3)))


def _legend(
    fig: Figure,
    scale: tuple[tuple[float, float], tuple[float, ...]],
    x: float,
    cmap: LinearSegmentedColormap = HEAT,
    lines: Sequence[str] = (),
) -> None:
    """The colour scale, and what the upright lines mean."""
    ends, ticks = scale
    norm, h, width = LogNorm(*ends), fig.get_figheight(), 0.3
    ax = fig.add_axes((x, 0.36 / h, width, 0.13 / h))
    ax.imshow(np.linspace(0, 1, 512)[None], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1))
    values = [f"{v}x" if v < ends[1] else f"{v}x+" for v in ticks]
    ax.set_xticks([0, *(float(norm(v)) for v in ticks)], ["usual", *values], fontsize=9)
    ax.get_xticklabels()[0].set_horizontalalignment("left")
    ax.set_yticks([])
    names = [k for k in MARKS if k == "change begins" or k in lines]
    fig.legend(
        [plt.Line2D([], [], **MARKS[k]) for k in names],
        names,
        loc="center left",
        bbox_to_anchor=(x + width + 0.02, 0.425 / h),
        ncol=3,
        frameon=False,
        fontsize=9.5,
        labelcolor=SUB,
        handlelength=1.1,
        columnspacing=1.4,
        borderaxespad=0,
    )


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


def _note(ax: Axes, row: int, n_rows: int, text: str, on: bool, cut: bool) -> None:
    """Say what happened in ``row``, to the right of it; ``cut`` it before it gets too small."""
    fig = ax.figure
    room = WIDTH * (1 - 0.74) - 0.15
    if _width(fig, text, fontsize=9.5) > room and "\n" not in text:
        text = text.replace(" ago, ", " ago,\n", 1)
    if cut:
        text = "\n".join(_shorten(fig, t, room / 0.7, fontsize=9.5) for t in text.split("\n"))
    ax.text(
        1.015,
        (n_rows - row - 0.5) / n_rows,
        text,
        transform=ax.transAxes,
        va="center",
        fontsize=_fit(fig, text, 9.5, room),
        color=INK if on else SUB,
        linespacing=1.35,
    )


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
        span = _duration(_length(s, views[1]), s.unit)
        for ax, text in zip(
            axes[0], ("the whole recording", f"close up: the last {span}"), strict=True
        ):
            ax.text(0, 1.0, text, transform=ax.transAxes, va="bottom", fontsize=9.5, color=SUB)
    return fig, axes


def _length(s: Scan, view: tuple[float, float]) -> float:
    """How long ``view`` is, in the unit of the scan."""
    share = (view[1] - view[0]) / {"hours": 1 / 24, "minutes": 1 / 1440, "seconds": 1 / 86400}.get(
        s.unit if s.time.dtype.kind == "M" else "", 1.0
    )
    return float(share)


def overview(s: Scan, title: str | None = None) -> Figure:
    """Which sensors changed, and from where on in their signals?"""
    now, hits = s.size[-1], s._listed
    show = list(range(len(s.names)))
    if len(show) > MAX_ROWS:
        show = sorted(s._order[:MAX_ROWS])
    # what is within the edge of usual stays grey, however large it is for another sensor
    seen = np.cumsum(np.insert(s._outside, 0, 0, axis=0), axis=0)
    back = np.maximum(np.arange(len(s.size)) + 1 - max(1, s.hold // 4), 0)
    recently = seen[1:] > seen[back]  # a size is steadied over a quarter of hold
    size = np.where(recently & (s.size >= USUAL_SIZE), s.size, 1.0)
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        tall = 0.72 if len(show) <= 12 else 0.62
        h = 2.35 + tall * len(show)
        x, per = _axis(s)
        e = s.n_earlier  # earlier runs were learned, but this figure is about the current one
        read_at = s._read_at(of_size=True)
        signs = {j: sign[0] for j in hits if (sign := s._first_sign(j))}
        since = {j: x[i] for j in hits if (i := s._began[j]) is not None}
        since |= {j: float(_numbers(np.asarray(t))) for j, t in signs.items()}
        for j, start in since.items():  # nothing of a change before its first sign
            i = int(np.searchsorted(_numbers(read_at)[e:], start)) + e
            grey = np.flatnonzero(size[:i, j] == 1.0)
            size[grey[-1] if len(grey) else 0 : i, j] = 1.0
        views = _views(s, x, per, min(since.values(), default=None))
        fig, (axes,) = _columns(s, views, h, [1.0])
        names, left = _row_names(fig, [s.names[j] for j in show], strong)
        fig.subplots_adjust(left=left, right=0.74, top=1 - 1.1 / h, bottom=1.2 / h, wspace=0.05)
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
                t, y, record = _strokes(s, j, x, per, view, n, read_at)
                low, high = _reach(s, j)
                y = row + 0.9 - 0.8 * (y.clip(low, high) - low) / (high - low)
                _draw_signal(ax, (t, y, record), size[:, j], SIZES[0], 1.0)
                if j in signs:
                    _mark(ax, since[j], row, "first sign")
                for i in s._beginnings[j]:
                    if x[i] >= view[0]:
                        _mark(ax, x[i], row)
                if (at := s._first_moves.get(j)) is not None and x[at] >= view[0]:
                    _mark(ax, x[at], row, "first move")
        axes[0].set_yticks(np.arange(len(show)) + 0.5, names, fontsize=11)
        for row, (j, label) in enumerate(zip(show, axes[0].get_yticklabels(), strict=True)):
            began, on = s._began[j], j in hits
            label.set_color(INK if on else SUB)
            label.set_fontweight(strong if on else "normal")
            times, calm = _times(now[j]), bool(now[j] < USUAL_SIZE)
            if on:
                note = "usual now" if calm else f"{times} now"
                note += ", {}: {}".format(*s._what(j))
                if began is not None:
                    nth = s._earlier(j) + 1
                    again = f" ({_nth(nth)})" if nth > 1 else ""
                    when = f"began {s._at(s.time[began])}{again}"
                    if j in signs:
                        when = f"first sign {s._at(signs[j])},\n{when}"
                    note = f"{when}\n{note}"
            elif j in s._first_moves:
                at = s._first_moves[j]
                note = f"first moved {s._at(s.time[at])},\nnot judged"
            elif calm:
                note = "usual"
                if over := len(s._beginnings[j]):
                    note += f" again, after {over} change{'s' * (over > 1)}"
            else:
                why = "not lasting" if s._outside[-1, j] else s._WITHIN
                note = f"{times} now, {why}"
            _note(axes[-1], row, len(show), note, on, s._what(j)[0] in s._own)
        name, rest = title or "Everything looks usual now", ""
        if title is None and hits:
            first = s._began[hits[0]]
            name = s.names[hits[0]]
            word = " changed first," if s._in_order() else " changed"
            rest = " is unusual now"
            if first is not None:
                rest = f"{word} {s._at(s.time[first])} ({s._ago(first)})"
        elif title is None and s._first_moves:
            j, at = next(iter(s._first_moves.items()))
            name, rest = s.names[j], f" moved for the first time {s._ago(at)}, the rest looks usual"
        elif title is None and s._stopped:
            name = "Everything looked usual before the last standstill"
        left_of = " left of the dashed line" * (s.n_usual > e)
        earlier = f"{' and' * bool(left_of)} from earlier runs" * bool(e)
        sub = "The signals, grey while usual. Colour: how unusual."
        sub += f" Usual is learned{left_of}{earlier}."
        if len(s.left_out):
            sub += f" {s._left_out_words().split('.')[0]}."
        if len(show) < len(s.names):
            sub = f"The {len(show)} most changed of {len(s.names)} sensors. {sub}"
        _head(fig, name, rest, sub, left, strong)
        shown = [("first sign", signs), ("first move", s._first_moves)]
        _legend(fig, SIZES, left, LINE, [k for k, there in shown if there])
        return _finish(fig)


def sensor(s: Scan, j: int, title: str | None = None) -> Figure:
    """Where in its signal did this sensor change, and what, seen from every angle?"""
    n_angles = len(s.angles)
    begun = [s._angle_beginnings(j, a) for a in range(n_angles)]
    began = [b[-1] if b else None for b in begun]
    still = np.median(s.distance[s._shown_in(None, True), j], axis=0) > 1.0
    starts = [(i, a) for a, i in enumerate(began) if i is not None]
    # healthy neighbours of a fault change their relation too, so it leads only on its own
    leading = [q for q in starts if s._telling[q[1]]] or starts
    changed = s._began[j] if j in s._listed else None
    sign = s._first_sign(j) if changed is not None else None
    # the signal has the colour of the farthest angle that counts
    counted = np.broadcast_to(s._counted, s.distance.shape)[:, j]
    far = np.where(counted, s.distance[:, j], 0.0).max(axis=1)
    far = np.where(s._outside[:, j], far, 0.0)
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        height, tall = 0.43 * n_angles, 2.0
        h = 2.45 + height + tall
        x, per = _axis(s)
        e = s.n_earlier
        since = None if changed is None else float(x[changed])
        if sign is not None:
            since = float(_numbers(np.asarray(sign[0])))
        views = _views(s, x, per, since)
        fig, axes = _columns(s, views, h, [tall, height])
        angles, left = _row_names(fig, s.angles, strong)
        fig.subplots_adjust(
            left=left, right=0.74, top=1 - 1.1 / h, bottom=1.2 / h, hspace=0.06, wspace=0.05
        )
        low, high = _reach(s, j)
        # worth a line only where the sensor has left it
        left_them = "relation" in s.angles and began[s.angles.index("relation")] is not None
        read_at = s._read_at()
        expected = s._expected(j) if changed is not None and left_them else None
        for (top, ax), view in zip(axes.T, views, strict=True):
            n = int(ax.get_position().width * WIDTH * 170 / 1.5)
            top.set_ylim(low - 0.04 * (high - low), high + 0.04 * (high - low))
            if since is not None:
                top.axvspan(since, view[1], color=TINT, lw=0, zorder=0)
            if expected is not None:
                top.plot(
                    *_strokes(s, j, x, per, view, n, read_at, expected)[:2], **MARKS[PREDICTED]
                )
            _draw_signal(top, _strokes(s, j, x, per, view, n, read_at), far, DISTANCES[0], 1.0)
            if sign is not None:
                top.axvline(since, gid="first sign", **MARKS["first sign"])
            if changed is not None:
                top.axvline(x[changed], gid="change begins", **MARKS["change begins"])
            top.grid(axis="y", color=GRID, lw=0.7)
            top.set_axisbelow(True)
            _usual_line(top, s, x)
            _cells(ax, s.distance[e:, j].T, x[e:], per, DISTANCES[0])
            ax.set_xlim(*view)
            ax.set_yticks([])
            _usual_line(ax, s, x)
            for a in range(n_angles):
                for b in begun[a]:
                    if x[b] >= view[0]:
                        _mark(ax, x[b], a)
        for top in axes[0, 1:]:
            top.tick_params(labelleft=False)
        axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.12g}"))
        axes[1, 0].set_yticks(np.arange(n_angles) + 0.5, angles, color=INK, fontsize=11)
        for a, i in enumerate(began):
            if i is not None:
                how = s._story(j, s.angles[a], i, bool(still[a]))
                note = f"{s._ago(i)}, {how}" + ("" if still[a] else "; back now")
            else:
                note = "unusual now, not lasting" if s.distance[-1, j, a] > 1.0 else "usual"
            _note(axes[1, -1], a, n_angles, note, i is not None, s.angles[a] in s._own)
        name, rest = title or s.names[j], ""
        if title is None:
            rest = " looks usual"
            if j in s._first_moves:
                rest = f" first moved {s._ago(s._first_moves[j])}, not judged"
            elif changed is not None:
                rest = f" changed {s._at(s.time[changed])} ({s._ago(changed)})"
            elif leading and not s._never_moved[j]:
                i, a = min(leading)
                word = "changed first," if min(begun[q][0] for _, q in leading) == i else "changed"
                rest = f": {s.angles[a]} {word} {s._ago(i)}"
        back = sum(not still[a] for _, a in starts)
        sub = f"{len(starts)} of {n_angles} angles left usual" + (
            f", {back} came back" if back else ""
        )
        if sign is not None:
            sub = f"First sign {s._at(sign[0])}, in {sign[1]}. {sub}"
        sub += ". Colour: distance from its own usual, 1x = the edge."
        _head(fig, name, rest, sub, left, strong)
        lines = [("first sign", sign), (PREDICTED, expected)]
        _legend(fig, DISTANCES, left, HEAT, [k for k, there in lines if there is not None])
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
        fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.14)
        if angle in s.frequencies:
            answer = _compare_frequencies(ax, s, j, angle, usual, now, changed, strong)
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
            answer = f"{angle}, {s._how(j, angle, s._shown_in(None, True))}"
        rest = f": {answer if changed else f'{angle} looks usual now'}" if title is None else ""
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
        span = _duration(-float(s._elapsed()[-recent]), s.unit)
        sub = f"The last {recent} records (from {span} ago) against the records learned as usual."
        _head(fig, title or name, rest, sub, 0.08, strong)
        return _finish(fig)


def replay(s: Scan, j: int, angle: str, title: str | None = None) -> Figure:
    """Is it rare? After usual against pieces of usual, each forgotten and then seen as new."""
    pieces, now = s._replayed(j, angle)
    farthest, most = float(np.nanmax(now)), max(float(np.nanmax(p)) for p in pieces)
    bottom = 0.1  # closer than this is all the same
    with _style(*s.names, *s.angles, title) as strong:
        fig, ax = plt.subplots(figsize=(WIDTH, 4.6))
        fig.subplots_adjust(left=0.08, right=0.97, top=0.77, bottom=0.14)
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
        ax.set_ylim(bottom, 1.4 * max(farthest, most, 1.5))
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}x"))
        ax.set_xlim(1, max(2, len(now), *(len(p) for p in pieces)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.10g}"))
        ax.set_xlabel("records since the piece, or the time after usual, began")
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
        rest = f": {angle} strayed no farther than pieces of usual"
        if _ratio(farthest) == _ratio(most):
            rest = f": {angle} strayed as far as pieces of usual"
        elif farthest > most:
            rest = f": {angle} strayed up to {_ratio(farthest)}, usual pieces up to {_ratio(most)}"
        floor = "1 spread" if angle == "spectrum" else "2 spreads"
        sub = f"1x = the farthest that the records still remembered strayed, at least {floor}."
        if max(len(p) for p in pieces) < len(now):
            sub += " The pieces are shorter than the time after usual: less time to stray."
        _head(fig, title or s.names[j], rest if title is None else "", sub, 0.08, strong)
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
) -> str:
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
    how = s._how(j, angle, s._shown_in(None, True))
    return f"now {how}" if angle == "rhythm" else how.replace(" around", " energy around")


def _ratio(r: float) -> str:
    return f"{r:.0f}x" if r >= 10 else f"{r:.1f}x" if r >= 1 else f"{r:.2g}x"


def time_left(t: TimeLeft, s: Scan | None = None, title: str | None = None) -> Figure:
    """How far is the next event? Past runs lined up at theirs, and the machine as it is now."""
    from tingescan.experimental import CAP, ENOUGH_RUNS, MIN_RUNS, _about

    def height(axis: Any) -> Any:
        return np.clip(axis / CAP + 1.0, 0.0, 1.0)

    unit = t.unit_
    with _style(unit, title) as strong:
        fig, ax = plt.subplots(figsize=(WIDTH, 5.0))
        left = 0.1
        fig.subplots_adjust(left=left, right=0.97, top=0.79, bottom=0.12)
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
        answer, sub = "Past runs, lined up at their events", "Each grey line is one past run."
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
            if p.clear:
                answer = f"About {_about(p.mid, unit)} left, {p.range}"
            elif p.n_runs >= MIN_RUNS:
                answer = f"Too early to say, probably more than {_about(p.low, unit)} left"
            else:
                answer = f"Not enough past runs to tell the time left ({MIN_RUNS} are needed)"
            sub = "Grey: past runs, lined up at their events. Blue: this machine, placed where it"
            sub += " looks most like them."
            if MIN_RUNS <= p.n_runs < ENOUGH_RUNS:
                sub += f" With fewer than {ENOUGH_RUNS} runs the range is often too narrow."
        ax.set_xlim(start, -0.02 * start)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel(f"{unit} before the event")
        ax.set_yticks([float(height(t._usual_axis)), 1], ["usual", "event"])
        ax.set_ylabel("how close it looks")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):,.10g}"))
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.95), labelcolor=SUB)
        _head(fig, title or answer, "", sub, left, strong)
        return _finish(fig)
