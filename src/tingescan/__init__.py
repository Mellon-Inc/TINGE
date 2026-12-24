"""TINGE: see what stopped being usual in your sensor data: where, since when, and how."""

from tingescan.align import CycleAligner, Cycles, find_cycles, trigger_starts
from tingescan.base import Detector, Transform
from tingescan.chain import Chain
from tingescan.defaults import default_transforms, default_window
from tingescan.detectors import ZScore
from tingescan.early import DriftReport, drift_delay, inject_drift
from tingescan.inject import Injected, inject
from tingescan.pipeline import Explanation, Pipeline
from tingescan.scan import AngleChange, Scan, SensorChange, scan
from tingescan.search import SearchReport, default_candidates, search
from tingescan.spectrum import Spectrum
from tingescan.transforms import (
    BandPower,
    ForecastResidual,
    Raw,
    RollingCorr,
    Slope,
    WindowStats,
    flair_forecaster,
    seasonal_naive,
)

__all__ = [
    "AngleChange",
    "BandPower",
    "Chain",
    "CycleAligner",
    "Cycles",
    "Detector",
    "DriftReport",
    "Explanation",
    "ForecastResidual",
    "Injected",
    "Pipeline",
    "Raw",
    "RollingCorr",
    "Scan",
    "SearchReport",
    "SensorChange",
    "Spectrum",
    "Slope",
    "Transform",
    "WindowStats",
    "ZScore",
    "__version__",
    "default_candidates",
    "default_transforms",
    "default_window",
    "drift_delay",
    "find_cycles",
    "flair_forecaster",
    "inject",
    "inject_drift",
    "scan",
    "search",
    "seasonal_naive",
    "trigger_starts",
]

__version__ = "0.1.1"
