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
from matplotlib.colors import LogNorm, to_rgb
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
    fig = look.overview(scan, title="Six sensors, one pulse that spreads")
    ax = fig.axes[0]
    n = len(scan.size)
    signals = [c for c in ax.collections if c.get_gid() == "signal"]
    full = [np.ma.array(c.get_array()) for c in signals]
    times = [np.array([q[1, 0] for q in c.get_segments()]) for c in signals]
    lines = [m for m in ax.lines if m.get_gid() in ("first sign", "change begins")]
    began = {
        int(m.get_ydata()[0]): m.get_xdata()[0] for m in lines if m.get_gid() == "change begins"
    }
    tints = {int(p.get_y()): p for p in ax.patches}
    notes = [(note, note.get_text()) for note in ax.texts]
    labels = ax.get_yticklabels()
    strong = labels[min(began)].get_fontweight()
    frames = []
    for k in range(step, n + 1, step):
        for signal, value, t in zip(signals, full, times, strict=True):
            signal.set_array(np.ma.masked_where(t >= k, value))
        for m in lines:
            m.set_visible(began[int(m.get_ydata()[0])] < k)
        for row, (note, text) in enumerate(notes):
            on = began.get(row, n) < k
            if row in tints:
                tints[row].set_visible(on)
                tints[row].set_width(max(k - tints[row].get_x(), 0))
            if k < n:
                now = f"{scan.size[k - 1, row]:.0f}x now"
                text = f"{now}, {text.splitlines()[-1].partition(', ')[2]}" if on else "usual"
            note.set_text(text)
            for shown in (note, labels[row]):
                shown.set_color(look.INK if on else look.SUB)
            labels[row].set_fontweight(strong if on else "normal")
        shot = io.BytesIO()
        fig.savefig(shot, dpi=dpi)
        frames.append(Image.open(shot).convert("RGB"))
    # one palette for all frames: the colour scale in 200 steps, greys for the text, white, the tint
    greys = np.repeat([*np.linspace(0x19, 0xE8, 54), 0xFF], 3).reshape(-1, 3)
    tint = 255 * np.array([to_rgb(look.TINT)])
    table = np.concatenate([255 * look.LINE(np.linspace(0, 1, 200))[:, :3], greys, tint])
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
    began = scan._began[MOTOR]
    assert began is not None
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
            ("(d) Date", "the two most changed angles that count"),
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
        look._cells(ax, scan.distance[:, MOTOR].T, record.astype(float), 1.0, look.DISTANCES[0])
        ax.set_yticks(np.arange(len(scan.angles)) + 0.5, scan.angles)

        ax, (low, high) = axes[3], look.SIZES[0]
        size = np.clip(scan.size[:, MOTOR], low, high)
        ax.plot(record, size, color=look.INK, lw=1.0)
        ax.scatter(record, size, c=size, cmap=look.LINE, norm=LogNorm(low, high), s=7, zorder=3)
        ax.axhline(3, color=look.PALE, lw=0.8)
        ax.plot([began] * 2, [low, high], color=look.INK, lw=2.2)
        sign = scan._first_sign(MOTOR)
        assert sign is not None
        ax.plot([sign[0]] * 2, [low, high], color=look.INK, lw=1.0)
        white = {"fc": "white", "lw": 0, "pad": 1.5}  # over the dashed line
        ax.text(
            sign[0] - 5, 20, f"first sign\nat record {sign[0]}", ha="right", va="center", bbox=white
        )
        ax.text(began + 6, 1.7, f"began at\nrecord {began}", va="center")
        ax.set_yscale("log")
        ax.set_yticks([1, 3, 10, 30], ["1x", "3x", "10x", "30x"])
        ax.minorticks_off()
        for ax in axes[1:]:
            ax.axvline(USUAL, color=look.INK, lw=0.9, ls=(0, (4, 3)))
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
