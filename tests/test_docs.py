"""The code in the README, in docs/parts.md and in the compressor example runs."""

import re
import runpy
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

import tingescan as tg

ROOT = Path(__file__).parents[1]


def _code(name: str) -> list[str]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)


def _table(n: int, seed: int) -> np.ndarray:
    """Two slow sensors that follow the same load."""
    rng = np.random.default_rng(seed)
    load = np.sin(np.arange(n) / 50) + np.sin(np.arange(n) / 23)
    return np.stack([load, 2 * load], axis=1) + rng.normal(0, 0.1, (n, 2))


def test_the_readme_code_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names: dict = {"run": _table(1200, 0), "monday": _table(1200, 1), "tuesday": _table(1200, 2)}
    (tmp_path / "records").mkdir()
    for i, record in enumerate(np.random.default_rng(0).normal(size=(260, 256, 2))):
        np.save(tmp_path / "records" / f"{i:03}.npy", record)
    for code in _code("README.md"):
        if "read_csv" in code:
            try:
                import pandas as pd
            except ImportError:
                continue
            time = pd.date_range("2026-01-01", periods=22_000, freq="10s", name="time")
            table = pd.DataFrame(_table(len(time), 3), index=time, columns=["flow", "current"])
            table.to_csv("sensors.csv")
        exec(code, names)
    assert names["scan"].angles[-2:] == ["peak", "slope"]


def test_links_and_images_exist():
    for page in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text(encoding="utf-8")):
            if not link.startswith("http"):
                assert (page.parent / link).exists(), f"{page.name} links to {link}"


@pytest.mark.filterwarnings("ignore")
def test_the_parts_page_runs(capsys):
    t = np.arange(3000)
    rng = np.random.default_rng(0)
    X = np.stack([np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 50)], axis=1)
    X += rng.normal(0, 0.1, X.shape)
    names = {"tg": tg, "np": np, "X_normal": X[:2000], "X": X[1500:]}
    for code in _code("docs/parts.md"):
        exec(code, names)
    assert np.isfinite(names["scores"][-1])


def test_the_example_of_the_compressor_runs(tmp_path, monkeypatch, capsys):
    pd = pytest.importorskip("pandas")
    path = ROOT / "examples" / "air_compressor.py"
    sensors = runpy.run_path(str(path))["SENSORS"]
    time = pd.date_range("2020-06-17", "2020-07-16", freq="3min", name="timestamp")
    x = np.random.default_rng(0).normal(size=(len(time), len(sensors)))
    data = tmp_path / "data.zip"
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("made up.csv", pd.DataFrame(x, index=time, columns=sensors).to_csv())
    monkeypatch.setattr(sys, "argv", [str(path), str(tmp_path / "out"), "--data", str(data)])
    runpy.run_path(str(path), run_name="__main__")
    assert "7 sensors" in capsys.readouterr().out
    assert len(list((tmp_path / "out").glob("*.png"))) == 2
