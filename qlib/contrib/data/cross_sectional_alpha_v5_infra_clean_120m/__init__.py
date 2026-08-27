"""Outcome-clean 120-minute cross-sectional alpha data contract.

This namespace is intentionally independent from the frozen V1--V4 data
loaders.  In particular it never uses a future label-validity flag to decide
whether a signal-time PIT member exists.
"""

from .dataset import (
    DYNAMIC_FEATURES,
    LOOKBACK,
    SLOW_FEATURES,
    V5RawDataset,
    V5ScaledDataset,
    fit_v5_train_scalers,
)
from .materialization import build_v5_materialization
from .population import PopulationContractError, normalize_audit_population
from .provider import SourceSemanticsV2MinuteProvider, V5ProviderError

__all__ = [
    "DYNAMIC_FEATURES",
    "LOOKBACK",
    "SLOW_FEATURES",
    "PopulationContractError",
    "SourceSemanticsV2MinuteProvider",
    "V5ProviderError",
    "V5RawDataset",
    "V5ScaledDataset",
    "build_v5_materialization",
    "fit_v5_train_scalers",
    "normalize_audit_population",
]
