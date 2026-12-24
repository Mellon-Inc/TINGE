"""The code in the README, in docs/parts.md, in the examples and in the notebooks runs."""

import json
import re
import runpy
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

import tingescan as tg

ROOT = Path(__file__).parents[1]


def _code(name: str) -> list[str]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)


def _output(name: str) -> str:
    return re.findall(r"^```text\n(.*?)^```", (ROOT / name).read_text("utf-8"), re.S | re.M)[0]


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
    for page in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text(encoding="utf-8")):
            if not link.startswith("http"):
                assert (page.parent / link).exists(), f"{page.name} links to {link}"


def test_the_japanese_readme_has_the_same_code_and_sections():
    english, japanese = ((ROOT / n).read_text("utf-8") for n in ("README.md", "README_ja.md"))
    english = english.replace("(README_ja.md)", "(README.md)")
    # code, headings, list items, table rows, links and images
    for pattern in (r"^```.*?^```", r"^#+ ", r"^(?:-|\d\.) ", r"^\|", r"\]\([^)#]+\)"):
        found = [re.findall(pattern, text, re.S | re.M) for text in (english, japanese)]
        assert found[0] == found[1]
    for text in (english, japanese):
        heads = re.findall(r"^#+ (.+)$", text, re.M)
        for anchor in re.findall(r"\]\(#([^)]+)\)", text):
            assert anchor in [h.lower().replace(" ", "-") for h in heads]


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


def _compressor(path: Path) -> None:
    """Noise in the form of the download of the compressor example."""
    pd = pytest.importorskip("pandas")
    sensors = runpy.run_path(str(ROOT / "examples" / "air_compressor.py"))["SENSORS"]
    time = pd.date_range("2020-06-17", "2020-07-16", freq="3min", name="timestamp")
    x = np.random.default_rng(0).normal(size=(len(time), len(sensors)))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("made up.csv", pd.DataFrame(x, index=time, columns=sensors).to_csv())


def test_the_example_of_the_compressor_runs(tmp_path, monkeypatch, capsys):
    path, data = ROOT / "examples" / "air_compressor.py", tmp_path / "data.zip"
    _compressor(data)
    monkeypatch.setattr(sys, "argv", [str(path), str(tmp_path / "out"), "--data", str(data)])
    runpy.run_path(str(path), run_name="__main__")
    assert "7 sensors" in capsys.readouterr().out
    assert len(list((tmp_path / "out").glob("*.png"))) == 2


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["quickstart", "air_compressor"])
def test_the_notebooks_run(name, tmp_path, monkeypatch, capsys):
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    _compressor(tmp_path / "metropt3.zip")
    cells = json.loads((ROOT / "examples" / f"{name}.ipynb").read_text("utf-8"))["cells"]
    names: dict = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(line for line in cell["source"] if line[0] != "%"), names)
    plt.close("all")
    printed = capsys.readouterr().out
    if name == "quickstart":  # the table that the README shows, and the one of the process data
        assert _output("README.md") in printed
        stored = [o.get("text", []) for c in cells for o in c.get("outputs", [])]
        assert _output("README.md") in ["".join(text) for text in stored]
        assert names["scan"].changed == ["motor", "gearbox", "bearing"]
        assert "first to change first: pressure\n" in printed
