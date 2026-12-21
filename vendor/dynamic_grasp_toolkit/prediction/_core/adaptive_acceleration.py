"""Causal adaptive correlated-acceleration model (adaptive Singer variant).

This is not CA with a changing Q: acceleration mean decays during a forecast.
Correlation time and acceleration noise scale adapt from posterior acceleration
and position/rotation innovation statistics, only when real observations arrive.
The adaptation rules are bounded engineering heuristics, not an optimality claim.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class AdaptiveAccelerationConfig:
    initial_tau: float = .5
    min_tau: float = .1
    max_tau: float = 1.5
    initial_std: float = .5
    min_std: float = .05
    max_std: float = 2.
    acceleration_smoothing: float = .1
    statistics_time: float = .5
    adaptation_time: float = .5

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError('Adaptive acceleration parameters must be positive and finite')
        if not self.min_tau <= self.initial_tau <= self.max_tau:
            raise ValueError('Initial tau must lie inside bounds')
        if not self.min_std <= self.initial_std <= self.max_std:
            raise ValueError('Initial acceleration std must lie inside bounds')


@lru_cache(maxsize=4096)
def _scalar_transition(dt, tau, std):
    a = np.array([[0., 1., 0.], [0., 0., 1.], [0., 0., -1/tau]])
    diffusion = np.diag([0., 0., 2*std*std/tau])
    integral = expm(np.block([[a, diffusion], [np.zeros((3, 3)), -a.T]])*dt)
    f = integral[:3, :3]
    q = integral[:3, 3:]@f.T
    return f, .5*(q+q.T)


def correlated_transition(dt, tau, std):
    if not np.isfinite([dt, tau, std]).all() or dt < 0 or tau <= 0 or std <= 0:
        raise ValueError('Invalid correlated acceleration transition')
    f, q = _scalar_transition(round(float(dt), 12), float(tau), float(std))
    return np.kron(f, np.eye(3)), np.kron(q, np.eye(3))


def motion_coefficients(dt, tau=None):
    """Return velocity increment, position increment, and acceleration retention.

    Optional tau=None is retained solely for old CA Jacobian reference tests.
    Production adaptive filters always supply a positive finite tau.
    """
    if tau is None:
        return dt, .5*dt*dt, 1.
    velocity = -tau*np.expm1(-dt/tau)
    return velocity, tau*(dt-velocity), np.exp(-dt/tau)


class AdaptiveAcceleration:
    def __init__(self, config=None):
        self.config = config or AdaptiveAccelerationConfig()
        self.tau, self.std = self.config.initial_tau, self.config.initial_std
        self.last_time = None
        self.observation_updates = 0
        self._smoothed_acceleration = np.zeros(3)
        self._acceleration_energy = self.std**2
        self._jerk_energy = self.std**2/self.tau**2
        self._nis = 3.

    def transition(self, dt):
        return correlated_transition(dt, self.tau, self.std)

    def observe(self, time, acceleration, innovation=None, innovation_covariance=None):
        if self.last_time is not None and time <= self.last_time:
            raise ValueError('Adaptation consumes each real observation once')
        acceleration = np.asarray(acceleration, float)
        if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
            raise ValueError('Acceleration must be a finite vector')
        if self.last_time is not None:
            cfg, dt = self.config, time-self.last_time
            weight = -np.expm1(-dt/cfg.acceleration_smoothing)
            previous = self._smoothed_acceleration.copy()
            self._smoothed_acceleration += weight*(acceleration-previous)
            jerk = (self._smoothed_acceleration-previous)/dt
            weight = -np.expm1(-dt/cfg.statistics_time)
            self._acceleration_energy += weight*(float(acceleration@acceleration)/3-self._acceleration_energy)
            self._jerk_energy += weight*(float(jerk@jerk)/3-self._jerk_energy)
            if innovation is not None:
                nis = float(innovation@np.linalg.solve(innovation_covariance, innovation))
                self._nis += weight*(np.clip(nis, 0., 30.)-self._nis)
            tau_target = np.sqrt(self._acceleration_energy/(self._jerk_energy+1e-12))
            tau_target = np.clip(tau_target, cfg.min_tau, cfg.max_tau)
            std_target = np.sqrt(self._acceleration_energy*np.clip(self._nis/3., .5, 2.))
            std_target = np.clip(std_target, cfg.min_std, cfg.max_std)
            weight = -np.expm1(-dt/cfg.adaptation_time)
            self.tau += weight*(tau_target-self.tau)
            self.std += weight*(std_target-self.std)
        self.last_time = float(time)
        self.observation_updates += 1

    def describe(self):
        return dict(tau_seconds=float(self.tau), acceleration_std=float(self.std),
                    source_observation_time=self.last_time, adaptation_updates=self.observation_updates,
                    normalized_innovation_squared=float(self._nis))
