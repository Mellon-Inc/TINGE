"""Transforms that turn raw series into representations where anomalies are easier to see."""

from tingescan.transforms.raw import Raw
from tingescan.transforms.relation import RollingCorr
from tingescan.transforms.residual import ForecastResidual, flair_forecaster, seasonal_naive
from tingescan.transforms.slope import Slope
from tingescan.transforms.spectral import BandPower
from tingescan.transforms.stats import WindowStats

__all__ = [
    "BandPower",
    "ForecastResidual",
    "Raw",
    "RollingCorr",
    "Slope",
    "WindowStats",
    "flair_forecaster",
    "seasonal_naive",
]
