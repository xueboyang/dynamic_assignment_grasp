"""Adaptive correlated acceleration + additive quaternion EKF; no IMU required."""
from .configs import AdaptiveEKFConfig
from .interface import BasePredictor
from ._core.pose_filter_models import PoseTrackingFilter


class AdaptiveEKFPredictor(BasePredictor):
    method = 'adaptive_ekf'

    def __init__(self, config=None, *, warmup_duration=1.):
        super().__init__(warmup_duration)
        self.config = config or AdaptiveEKFConfig()
        self._build()

    def _build(self):
        self._model = PoseTrackingFilter('EKF', self.config)

    def _update(self, pose):
        self._model.update(pose)

    def _snapshot(self, horizon):
        return self._model.snapshot(horizon)

    def diagnostics(self):
        return dict(super().diagnostics(), translation=self._model.translation_model.describe(),
                    angular=self._model.angular_model.describe())
