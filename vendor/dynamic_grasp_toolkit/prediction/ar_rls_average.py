"""0.1s average motion rates -> independent scalar AR-RLS -> ZOH integration."""
from .configs import ARConfig
from .interface import BasePredictor
from ._core.online_ar_prediction import OnlineARPosePredictor


class ARRLSAveragePredictor(BasePredictor):
    method = 'ar_rls_average'

    def __init__(self, config=None, *, warmup_duration=1.):
        super().__init__(warmup_duration)
        self.config = config or ARConfig()
        self._build()

    def _build(self):
        self._model = OnlineARPosePredictor(self.config)

    def _update(self, pose):
        self._model.update(pose)

    def _algorithm_ready(self):
        return self._model.parameter_updates > 0

    def _snapshot(self, horizon):
        return self._model.snapshot(horizon)

    def diagnostics(self):
        return dict(super().diagnostics(), parameter_updates=self._model.parameter_updates)
