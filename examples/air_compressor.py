"""A real machine: the air compressor of a metro train, in the week that ends in an air leak.

Run it (the first run downloads 208 MB)::

    pip install pandas
    python examples/air_compressor.py [OUT_DIR] [--data metropt3.zip]

The first three weeks are learned as usual, the week after is compared with them. It prints
the table and saves two figures to OUT_DIR (default: here): ``air_compressor.png``, every
sensor over time, and ``air_compressor_H1.png``, the sensor that changed first.

The leak is one of four that were reported in these seven months. TINGE marks two of
them, both after the reported start, and this is one of the two (see docs/evidence.md). The
settings were tuned on these data.

Data: MetroPT-3 by Davari, Veloso, Ribeiro and Gama, UCI Machine Learning Repository,
https://doi.org/10.24432/C5VW3R, licensed under CC BY 4.0. Needs tingescan and pandas.
"""

import argparse
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

import tingescan as tg

URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
SENSORS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
END = pd.Timestamp("2020-07-15 19:00")  # the leak was reported from 14:30 to here
WATCH, LEARN = pd.Timedelta(days=7), pd.Timedelta(days=21)


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"Downloading {URL} to {path} ...")
        part = path.with_name(path.name + ".part")  # an interrupted download is not taken for whole
        with urllib.request.urlopen(URL) as source, open(part, "wb") as target:
            shutil.copyfileobj(source, target)
        part.rename(path)
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        return pd.read_csv(
            io.BytesIO(z.read(name)),
            usecols=["timestamp", *SENSORS],
            index_col="timestamp",
            parse_dates=True,
        )[SENSORS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan the air compressor of a metro train.")
    parser.add_argument("out", nargs="?", type=Path, default=Path("."), metavar="OUT_DIR")
    parser.add_argument(
        "--data", type=Path, default=Path("metropt3.zip"), help="the downloaded zip"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load(args.data)
    part = df.loc[END - WATCH - LEARN : END]
    n_usual = int((part.index < END - WATCH).sum())
    # one row every 10 seconds or so: records of 30 minutes, one every 15 minutes, a change
    # counts when it lasts 16 records, or fewer at the end of the data
    scan = tg.scan(part, usual=n_usual, window=180, step=90, smooth=4, hold=16)
    print(scan)
    scan.plot().savefig(args.out / "air_compressor.png", dpi=150)
    scan.plot("H1").savefig(args.out / "air_compressor_H1.png", dpi=150)


if __name__ == "__main__":
    main()
