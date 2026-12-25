"""The figures of the README that no example draws.

Run it from the root of the repository::

    python docs/figures.py [OUT_DIR]

It writes to OUT_DIR (default: ``docs/images``) ``quick_look.gif``, the first figure drawn as time
passes, and ``how_it_works.png``, the way from the records to a dated change. Both show the
simulated data of ``examples/quick_look.py``. Needs tingescan only.
"""

import io
import runpy
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from PIL import Image

import tingescan as tg
from tingescan import _figures as look

ROOT = Path(__file__).parents[1]
FS, USUAL, MOTOR = 1000, 100, 1


def quick_look() -> tuple[np.ndarray, tg.Scan]:
    """The records and the scan of the example."""
    argv = sys.argv
    with tempfile.TemporaryDirectory() as out:
        sys.argv = ["quick_look.py", out]
        try:
            made = runpy.run_path(str(ROOT / "examples" / "quick_look.py"))
        finally:
            sys.argv = argv
    return made["X"], made["scan"]


def animate(scan: tg.Scan, path: Path, step: int = 6, dpi: int = 90) -> None:
    """The signals of all sensors, ``step`` records more in every frame."""
    fig = look.overview(scan)
    ax = fig.axes[0]
    n = len(scan.size)
    signals = [c for c in ax.collections if c.get_gid() == "signal"]
    full = [np.ma.array(c.get_array()) for c in signals]
    times = [np.array([q[1, 0] for q in c.get_segments()]) for c in signals]
    lines = [m for m in ax.lines if m.get_gid() == "change begins"]
    began = {int(m.get_ydata()[0]): m.get_xdata()[0] for m in lines}
    tints = {int(p.get_y()): p for p in ax.patches}
    labels = ax.get_yticklabels()
    strong = labels[min(began)].get_fontweight()
    frames = []
    for k in range(step, n + 1, step):
        for signal, value, t in zip(signals, full, times, strict=True):
            signal.set_array(np.ma.masked_where(t >= k, value))
        for m in lines:
            m.set_visible(began[int(m.get_ydata()[0])] < k)
        for row, label in enumerate(labels):
            on = began.get(row, n) < k
            if row in tints:
                tints[row].set_visible(on)
                tints[row].set_width(max(k - tints[row].get_x(), 0))
            label.set_color(look.INK if on else look.SUB)
            label.set_fontweight(strong if on else "normal")
        shot = io.BytesIO()
        fig.savefig(shot, dpi=dpi)
        frames.append(Image.open(shot).convert("RGB"))
    # one palette for all frames: the two colour scales, greys for the text, white, the tint
    greys = np.repeat([*np.linspace(0x19, 0xE8, 54), 0xFF], 3).reshape(-1, 3)
    tint = 255 * np.array([to_rgb(look.TINT)])
    scales = [255 * m(np.linspace(0, 1, k))[:, :3] for m, k in ((look.LINE, 120), (look.HEAT, 80))]
    table = np.concatenate([*scales, greys, tint])
    colours = Image.new("P", (1, 1))
    colours.putpalette(table.round().astype(int).ravel().tolist())
    drawn = [f.quantize(palette=colours, dither=Image.Dither.NONE) for f in frames]
    wait = [70] * (len(drawn) - 1) + [2800]
    drawn[0].save(
        path, save_all=True, append_images=drawn[1:], duration=wait, loop=0, optimize=True
    )


def pipeline(X: np.ndarray, scan: tg.Scan) -> Figure:
    """From the records of the motor to the time at which it changed."""
    name, record = scan.names[MOTOR], np.arange(len(X))
    began = int(scan.sensors()[0].began)
    a = scan.angles.index("spread")
    v, d = scan.features["spread"][:, MOTOR, 0], scan.distance[:, MOTOR, a]
    # distance = |v - median| / edge, a straight line once v is above the median
    edge, median = np.polyfit(d[began:], v[began:], 1)
    with look._style() as strong, mpl.rc_context({"font.size": 9}):
        fig = plt.figure(figsize=(13, 3.1))
        axes = [fig.add_axes((x, 0.17, 0.2, 0.62)) for x in (0.03, 0.27, 0.54, 0.79)]
        heads = [
            ("(a) Records", f"{name}: a usual one, and the latest"),
            ("(b) Describe", "one angle: spread, on a log scale"),
            ("(c) Measure", "distance from usual on every angle"),
            ("(d) Date", f"the change begins at record {began}"),
        ]
        for ax, (head, sub) in zip(axes, heads, strict=True):
            ax.text(0, 1.17, head, transform=ax.transAxes, fontsize=12, weight=strong)
            ax.text(0, 1.06, sub, transform=ax.transAxes, color=look.SUB)

        ax, t = axes[0], np.arange(250) / FS
        ax.plot(t, X[20, : len(t), MOTOR] + 9, color=look.PALE, lw=0.8)
        ax.plot(t, X[-1, : len(t), MOTOR] - 4, color=look.RED, lw=0.8)
        ax.set_yticks([9, -4], ["usual", "now"], rotation=90, va="center")
        ax.set_xlabel("seconds")

        ax = axes[1]
        ax.axhspan(median - edge, median + edge, color=look.GRID, lw=0)
        ax.axhline(median, color=look.PALE, lw=0.8)
        ax.plot(record, v, color=look.INK, lw=1.2)

        ax = axes[2]
        look._cells(ax, scan.distance[:, MOTOR].T, record.astype(float), 1.0, len(X))
        ax.set_yticks(np.arange(len(scan.angles)) + 0.5, scan.angles)

        ax, x = axes[3], record.astype(float)
        strokes = look._strokes(scan, MOTOR, x, 1.0, (0, len(X)), 320, x)
        look._draw_signal(ax, strokes, scan._drawn[:, MOTOR], 1.0)
        ax.axvline(began, **look.MARKS["change begins"])
        ax.set_ylim(*look._reach(scan, MOTOR))
        ax.set_yticks([])
        for ax in axes[1:]:
            ax.axvline(USUAL, **look.MARKS["end of usual"])
            ax.set_xlim(0, len(X))
            ax.set_xticks([0, 100, 200, 300])
            ax.set_xlabel("record")
        return look._finish(fig)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "images")
    out.mkdir(parents=True, exist_ok=True)
    X, scan = quick_look()
    animate(scan, out / "quick_look.gif")
    pipeline(X, scan).savefig(out / "how_it_works.png", dpi=150)


if __name__ == "__main__":
    main()
