"""Pure-Python thermal model core (standard library + numpy, no Home Assistant imports)."""

from __future__ import annotations

from .base import (
    ForecastPoint,
    ModelConfig,
    PreheatEstimate,
    QualityReport,
    Sample,
    ThermalModel,
    ThermalParameters,
)
from .model import ZoneModel


def create_model(config: ModelConfig | None = None) -> ThermalModel:
    """Factory used by the integration (the v1 zone model)."""
    return ZoneModel(config or ModelConfig())


__all__ = [
    "ForecastPoint",
    "ModelConfig",
    "PreheatEstimate",
    "QualityReport",
    "Sample",
    "ThermalModel",
    "ThermalParameters",
    "ZoneModel",
    "create_model",
]
