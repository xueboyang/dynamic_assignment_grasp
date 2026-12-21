"""Causal derivative fit -> AR-RLS future rates -> linear rate interpolation."""
import numpy as np

from .configs import ARConfig
from .interface import BasePredictor
from ._core.ar_derivative_prediction import CausalDerivativeEstimator, DerivativeTargetAR, DerivativeForecast


class ARRLSLinearPredictor(BasePredictor):
    method = 'ar_rls_linear'

    def __init__(self, config=None, *, warmup_duration=1., derivative_window=.3, integration_step=.005):
        super().__init__(warmup_duration)
        if any(not np.isfinite(value) or value <= 0 for value in [derivative_window, integration_step]):
            raise ValueError('Derivative window and integration step must be positive and finite')
        self.config = config or ARConfig()
        self.derivative_window = float(derivative_window)
        self.integration_step = float(integration_step)
        self._build()

    def _build(self):
        self._extractor = CausalDerivativeEstimator(window=self.derivative_window)
        self._model = DerivativeTargetAR('velocity', self.config)
        self._derivatives = None

    def _update(self, pose):
        # Anchor the RLS phase to the first RAW observation, not the first valid
        # derivative estimate, which occurs later during estimator warmup.
        self._model.rls_clock.observe(pose.time)
        self._derivatives = self._extractor.update(pose)
        if self._derivatives is not None:
            self._model.update(pose.time, self._derivatives[0])

    def _algorithm_ready(self):
        return self._derivatives is not None and self._model.parameter_updates > 0

    def _snapshot(self, horizon):
        nodes, _ = self._model.forecast_nodes(horizon)
        rate, acceleration = self._derivatives
        return DerivativeForecast(self.last_pose, rate, acceleration, nodes,
            'velocity', 'linear', horizon=horizon, step=self.config.model_step,
            integration_step=self.integration_step)

    def diagnostics(self):
        return dict(super().diagnostics(), parameter_updates=self._model.parameter_updates,
                    derivative_frames=self._model.update_count)
