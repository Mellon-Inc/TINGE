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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter
from numpy.typing import NDArray

from tingescan._rules import BEGIN_TIMES, MAX_DOUBLINGS, USUAL_SIZE
from tingescan.scan import _duration, _nth, _times

if TYPE_CHECKING:
    from tingescan.experimental import TimeLeft
    from tingescan.scan import Scan

INK, SUB, FAINT, GRID = "#191919", "#666666", "#c9c9c9", "#e8e8e8"
RED, BLUE, PALE = "#e2484f", "#257de0", "#9a9a9a"
# from usual to far out, darker all the way, so that it can be read without telling hues apart
HEAT = LinearSegmentedColormap.from_list(
    "tinge", ["#f3f4f5", "#fde3cf", "#fcbf93", "#f78a63", "#e2484f", "#a81f5c", "#4d1150"], 512
)
# the first and the last value of a colour scale, and the values written below it
SIZES = (1.0, 2.0**MAX_DOUBLINGS), (2, 3, 5, 10, 20, 50)
DISTANCES = (0.5, 50.0), (1, 2, 3, 5, 10, 20, 50)
WIDTH = 11.0  # inches
MAX_ROWS = 40  # sensors in one overview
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


def _edges(s: Scan) -> tuple[NDArray[np.float64], float]:
    """Left edge of every record on the time axis, and the usual interval between records."""
    x = s._elapsed()
    steps = np.diff(x[s.n_earlier :])
    steps = steps[steps > 0]
    return x, float(np.median(steps)) if steps.size else 1.0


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
    first_moves: bool = False,
) -> None:
    """The colour scale, and what the upright lines mean."""
    ends, ticks = scale
    norm, h, width = LogNorm(*ends), fig.get_figheight(), 0.3
    ax = fig.add_axes((x, 0.36 / h, width, 0.13 / h))
    ax.imshow(np.linspace(0, 1, 512)[None], cmap=HEAT, aspect="auto", extent=(0, 1, 0, 1))
    names = [f"{v}x" if v < ends[1] else f"{v}x+" for v in ticks]
    ax.set_xticks([0, *(float(norm(v)) for v in ticks)], ["usual", *names], fontsize=9)
    ax.get_xticklabels()[0].set_horizontalalignment("left")
    ax.set_yticks([])
    lines = {"change begins": INK, **({"first move": PALE} if first_moves else {})}
    fig.legend(
        [plt.Line2D([], [], color=c, lw=2.4) for c in lines.values()],
        list(lines),
        loc="center left",
        bbox_to_anchor=(x + width + 0.02, 0.425 / h),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=SUB,
        handlelength=1.1,
        columnspacing=1.4,
        borderaxespad=0,
    )


def _begin(ax: Axes, x: float, row: int, color: str = INK) -> None:
    edge = [withStroke(linewidth=4.4, foreground="white")]
    gid = "change begins" if color == INK else "first move"  # the name of the line in an SVG
    ax.plot([x, x], [row + 0.05, row + 0.95], color=color, lw=2.4, path_effects=edge, gid=gid)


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


def overview(s: Scan, title: str | None = None) -> Figure:
    """Which sensors changed, and when?"""
    now, hits = s.size[-1], s._listed
    show = list(range(len(s.names)))
    if len(show) > MAX_ROWS:
        show = sorted(s._order[:MAX_ROWS])
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        h = 2.35 + 0.55 * len(show)
        fig, ax = plt.subplots(figsize=(WIDTH, h))
        names, left = _row_names(fig, [s.names[j] for j in show], strong)
        fig.subplots_adjust(left=left, right=0.74, top=1 - 1.05 / h, bottom=1.2 / h)
        x, per = _edges(s)
        e = s.n_earlier  # earlier runs were learned, but this figure is about the current one
        _cells(ax, s.size[e:, show].T, x[e:], per, SIZES[0])
        _usual_line(ax, s, x)
        ax.set_yticks(np.arange(len(show)) + 0.5, names, fontsize=11)
        ax.set_xlabel(f"{s.unit} before the last record")
        for row, (j, label) in enumerate(zip(show, ax.get_yticklabels(), strict=True)):
            began, on = s._began[j], j in hits
            for i in s._beginnings[j]:
                _begin(ax, x[i], row)
            label.set_color(INK if on else SUB)
            label.set_fontweight(strong if on else "normal")
            size, calm = _times(now[j]), bool(now[j] < USUAL_SIZE)
            if on:
                note = "usual now" if calm else f"{size} now"
                note += "" if began is None else f", began {s._ago(began)}"
                times = s._earlier(j) + 1
                note += f" ({_nth(times)})" if times > 1 else ""
                note += "\n{}: {}".format(*s._what(j))
            elif j in s._first_moves:
                at = s._first_moves[j]
                _begin(ax, x[at], row, PALE)
                note = f"first moved {s._ago(at)}, not judged"
            elif calm:
                note = "usual"
                if times := len(s._beginnings[j]):
                    note += f" again, after {times} change{'s' * (times > 1)}"
            else:
                why = "not lasting" if s._outside[-1, j] else s._WITHIN
                note = f"{size} now, {why}"
            _note(ax, row, len(show), note, on, s._what(j)[0] in s._own)
        name, rest = title or "Everything looks usual now", ""
        if title is None and hits:
            first = s._began[hits[0]]
            name = s.names[hits[0]]
            word = " changed first," if s._in_order() else " changed"
            rest = f"{word} {s._ago(first)}" if first is not None else " is unusual now"
        elif title is None and s._first_moves:
            j, at = next(iter(s._first_moves.items()))
            name, rest = s.names[j], f" moved for the first time {s._ago(at)}, the rest looks usual"
        elif title is None and s._stopped:
            name = "Everything looked usual before the last standstill"
        sub = f"Colour: size of the change. A change begins when it stays {BEGIN_TIMES:g}x usual."
        left_of = " left of the dashed line" * (s.n_usual > e)
        earlier = f"{' and' * bool(left_of)} from earlier runs" * bool(e)
        sub += f" Usual is learned{left_of}{earlier}."
        if len(s.left_out):
            sub += f" {s._left_out_words().split('.')[0]}."
        if len(show) < len(s.names):
            sub = f"The {len(show)} most changed of {len(s.names)} sensors. {sub}"
        _head(fig, name, rest, sub, left, strong)
        _legend(fig, SIZES, left, bool(s._first_moves))
        return _finish(fig)


def sensor(s: Scan, j: int, title: str | None = None) -> Figure:
    """What changed on this sensor, seen from every angle?"""
    n_angles = len(s.angles)
    begun = [s._angle_beginnings(j, a) for a in range(n_angles)]
    began = [b[-1] if b else None for b in begun]
    still = np.median(s.distance[s._shown_in(None, True), j], axis=0) > 1.0
    curve = np.exp(s.features["spread"][:, j, 0]) if s._fast else s.features["level"][:, j, 0]
    with _style(*s.names, *s.angles, s.unit, title) as strong:
        height = 0.43 * n_angles
        h = 3.55 + height
        fig, (top, ax) = plt.subplots(
            2, 1, figsize=(WIDTH, h), height_ratios=[1.25, height], sharex=True
        )
        angles, left = _row_names(fig, s.angles, strong)
        fig.subplots_adjust(left=left, right=0.74, top=1 - 1.05 / h, bottom=1.2 / h, hspace=0.1)
        x, per = _edges(s)
        e = s.n_earlier
        pause = np.flatnonzero(np.diff(x[e:]) > GAP * per) + 1
        top.plot(
            np.insert(x[e:], pause, np.nan),
            np.insert(curve[e:], pause, np.nan),
            color=SUB,
            lw=1.1,
        )
        top.set_ylabel("variation (std)" if s._fast else "level")
        top.grid(axis="y", color=GRID, lw=0.7)
        top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.12g}"))
        _usual_line(top, s, x)
        learned = "learned as usual" if s.n_usual > e else "usual: learned from earlier runs"
        top.text(0, 1.02, learned, transform=top.transAxes, va="bottom", fontsize=9, color=SUB)
        _cells(ax, s.distance[e:, j].T, x[e:], per, DISTANCES[0])
        _usual_line(ax, s, x)
        ax.set_yticks(np.arange(n_angles) + 0.5, angles, color=INK, fontsize=11)
        ax.set_xlabel(f"{s.unit} before the last record")
        for a, i in enumerate(began):
            for b in begun[a]:
                _begin(ax, x[b], a)
            if i is not None:
                how = s._story(j, s.angles[a], i, bool(still[a]))
                note = f"{s._ago(i)}, {how}" + ("" if still[a] else "; back now")
            else:
                note = "unusual now, not lasting" if s.distance[-1, j, a] > 1.0 else "usual"
            _note(ax, a, n_angles, note, i is not None, s.angles[a] in s._own)
        starts = [(i, a) for a, i in enumerate(began) if i is not None]
        # healthy neighbours of a fault change their relation too, so it leads only on its own
        leading = [q for q in starts if s._telling[q[1]]] or starts
        name, rest = title or s.names[j], ""
        if title is None:
            rest = " looks usual"
            if j in s._first_moves:
                rest = f" first moved {s._ago(s._first_moves[j])}, not judged"
            elif leading and not s._never_moved[j]:
                i, a = min(leading)
                word = "changed first," if min(begun[q][0] for _, q in leading) == i else "changed"
                rest = f": {s.angles[a]} {word} {s._ago(i)}"
        back = sum(not still[a] for _, a in starts)
        sub = f"{len(starts)} of {n_angles} angles left usual" + (
            f", {back} came back" if back else ""
        )
        sub += ". Colour: distance from its own usual, 1x = the edge."
        _head(fig, name, rest, sub, left, strong)
        _legend(fig, DISTANCES, left)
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
