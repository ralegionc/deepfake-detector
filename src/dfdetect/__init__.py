"""Calibrated deepfake / synthetic-image detection with conformal guarantees."""

from .calibration import (
    IsotonicCalibrator,
    PlattScaler,
    TemperatureScaler,
    calibration_report,
    expected_calibration_error,
)
from .conformal import MondrianConformal, SplitConformal, coverage_report
from .model import DeepfakeDetector, DetectorConfig, Verdict

__version__ = "0.1.0"

__all__ = [
    "DeepfakeDetector",
    "DetectorConfig",
    "Verdict",
    "TemperatureScaler",
    "PlattScaler",
    "IsotonicCalibrator",
    "SplitConformal",
    "MondrianConformal",
    "calibration_report",
    "coverage_report",
    "expected_calibration_error",
    "__version__",
]
