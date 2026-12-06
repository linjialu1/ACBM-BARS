"""ACBM-BARS: Bounded Anisotropic Replay with Shrinkage for Exemplar-Free TSCIL."""

from .bars import BARSReplay, ClassStats
from .descriptors import (
    extract_physical_descriptors,
    extract_uci_har_descriptors,
    extract_uwave_descriptors,
    extract_wisdm_descriptors,
)
from .model import ACBMModel, MeanPooledCfCEncoder

__all__ = [
    "ACBMModel",
    "BARSReplay",
    "ClassStats",
    "MeanPooledCfCEncoder",
    "extract_physical_descriptors",
    "extract_uci_har_descriptors",
    "extract_uwave_descriptors",
    "extract_wisdm_descriptors",
]
