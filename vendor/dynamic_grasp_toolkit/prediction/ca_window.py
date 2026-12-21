"""Full latest 1s -> quadratic position/rotation fit -> analytical extrapolation."""
from collections import deque

from .configs import CAConfig
from .interface import BasePredictor
from ._core.ca_window import fit_ca_window


class WindowCAPredictor(BasePredictor):
    method = 'ca_window'

    def __init__(self, config=None, *, warmup_duration=None):
        self.config = config or CAConfig()
        super().__init__(self.config.window if warmup_duration is None else warmup_duration)
        self._build()

    def _build(self):
        self._observations = deque()

    def _update(self, pose):
        self._observations.append(pose)
        while len(self._observations) > 1 and self._observations[1].time <= pose.time-self.config.window:
            self._observations.popleft()

    def _algorithm_ready(self):
        return (len(self._observations) >= 5
                and self._observations[-1].time-self._observations[0].time >= .05)

    def _snapshot(self, horizon):
        return fit_ca_window(self._observations, horizon, self.config.window)

    def diagnostics(self):
        return dict(super().diagnostics(), buffer_size=len(self._observations), window_s=self.config.window)
