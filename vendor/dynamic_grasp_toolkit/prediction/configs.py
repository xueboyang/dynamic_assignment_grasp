"""Public configuration; numerical kernels retain their original defaults."""
from dataclasses import dataclass
from typing import Optional
import numpy as np

from ._core.online_ar_prediction import OnlineARConfig
from ._core.pose_filter_models import PoseFilterConfig as AdaptiveEKFConfig
from ._core.adaptive_acceleration import AdaptiveAccelerationConfig


@dataclass(frozen=True)
class ARConfig(OnlineARConfig):
    """The current tested AR(2)/0.1s, RLS 0.02s, tau=3s, P0=1000I preset."""
    rls_update_interval: Optional[float] = .02


@dataclass(frozen=True)
class CAConfig:
    """Full observation window used for the unconditional quadratic fit."""
    window: float = 1.

    def __post_init__(self):
        if not np.isfinite(self.window) or self.window <= 0:
            raise ValueError('CA window must be positive and finite')


__all__ = ['ARConfig', 'CAConfig', 'AdaptiveEKFConfig', 'AdaptiveAccelerationConfig']
