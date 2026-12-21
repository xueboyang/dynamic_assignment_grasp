"""Explicit KF / additive-quaternion EKF / multiplicative ESKF comparison.

Position uses the same adaptive correlated acceleration for all filters. Linear KF uses an
unwrapped rotation-vector chart. EKF has a 10D additive quaternion angular state;
ESKF has a nominal quaternion with a 9D left-error angular state and reset.
These are pose-observation tracking models, not IMU navigation filters.
"""
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from ..types import Pose
from .adaptive_acceleration import AdaptiveAcceleration, AdaptiveAccelerationConfig, motion_coefficients


@dataclass(frozen=True)
class PoseFilterConfig:
    position_std: float = .0005
    rotation_std: float = np.deg2rad(.05)
    translation: AdaptiveAccelerationConfig = field(default_factory=AdaptiveAccelerationConfig)
    angular: AdaptiveAccelerationConfig = field(default_factory=lambda: AdaptiveAccelerationConfig(
        initial_std=2., min_std=.1, max_std=8.))

    def __post_init__(self):
        if not np.isfinite([self.position_std, self.rotation_std]).all() or min(self.position_std, self.rotation_std) <= 0:
            raise ValueError('Measurement stds must be positive and finite')


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def qleft(q):
    w, v = q[0], q[1:]
    return np.block([[np.array([[w]]), -v[None]], [v[:, None], w*np.eye(3)+skew(v)]])


def qright(q):
    w, v = q[0], q[1:]
    return np.block([[np.array([[w]]), -v[None]], [v[:, None], w*np.eye(3)-skew(v)]])


def quaternion_exp(phi):
    return Rotation.from_rotvec(phi).as_quat()[[3, 0, 1, 2]]


def quaternion_exp_jacobian(phi):
    angle = np.linalg.norm(phi)
    if angle < 1e-6:
        return np.vstack((-.25*phi, (.5-angle*angle/48)*np.eye(3)-np.outer(phi, phi)/24))
    s = np.sin(angle/2)/angle
    bottom = s*np.eye(3)+(.5*angle*np.cos(angle/2)-np.sin(angle/2))/angle**3*np.outer(phi, phi)
    return np.vstack((-.5*np.sin(angle/2)*phi/angle, bottom))


def left_jacobian(phi):
    angle = np.linalg.norm(phi)
    k = skew(phi)
    if angle < 1e-6:
        return np.eye(3)+.5*k+k@k/6
    return np.eye(3)+(1-np.cos(angle))/angle**2*k+(angle-np.sin(angle))/angle**3*k@k


def quaternion_transition(state, dt, tau=None):
    q, omega, alpha = state[:4], state[4:7], state[7:]
    velocity, position, retention = motion_coefficients(dt, tau)
    phi = dt*omega+position*alpha
    increment = quaternion_exp(phi)
    result = np.r_[qleft(increment)@q, omega+velocity*alpha, retention*alpha]
    f = np.eye(10)
    f[:4, :4] = qleft(increment)
    derivative = qright(q)@quaternion_exp_jacobian(phi)
    f[:4, 4:7] = dt*derivative
    f[:4, 7:] = position*derivative
    f[4:7, 7:] = velocity*np.eye(3)
    f[7:, 7:] = retention*np.eye(3)
    return result, f


def eskf_transition(omega, alpha, dt, tau=None):
    velocity, position, retention = motion_coefficients(dt, tau)
    phi = dt*omega+position*alpha
    f = np.eye(9)
    f[:3, :3] = Rotation.from_rotvec(phi).as_matrix()
    f[:3, 3:6] = dt*left_jacobian(phi)
    f[:3, 6:] = position*left_jacobian(phi)
    f[3:6, 6:] = velocity*np.eye(3)
    f[6:, 6:] = retention*np.eye(3)
    return f


def correct(p, h, innovation, noise):
    s = h@p@h.T+noise
    k = np.linalg.solve(s, h@p).T
    j = np.eye(len(p))-k@h
    p = j@p@j.T+k@noise@k.T
    return k@innovation, .5*(p+p.T)


class FrozenPoseFilter:
    def __init__(self, filter_state, horizon):
        self._state = deepcopy(filter_state)
        self.origin_time = filter_state.last_time
        self.horizon = horizon
        self._trajectory = None

    def predict(self, time):
        dt = time-self.origin_time
        if not np.isfinite(dt) or dt < -1e-9 or dt > self.horizon+1e-9:
            raise ValueError('Time outside frozen filter horizon')
        index = round(dt/.02)
        if abs(index*.02-dt) < 1e-9 and index >= 0:
            if self._trajectory is None:
                state = deepcopy(self._state)
                self._trajectory = [state.pose(self.origin_time)]
                for step in range(1, int(np.floor(self.horizon/.02+1e-9))+1):
                    state._propagate(.02)
                    self._trajectory.append(state.pose(self.origin_time+step*.02))
            pose = self._trajectory[index]
            return Pose(time, pose.position, pose.quaternion)
        state = deepcopy(self._state)
        remaining = max(0., dt)
        while remaining > 1e-12:
            step = min(.02, remaining)
            state._propagate(step)
            remaining -= step
        return state.pose(time)


class PoseTrackingFilter:
    def __init__(self, kind='KF', config=None):
        if kind not in ('KF', 'EKF', 'ESKF'):
            raise ValueError('Unknown filter kind')
        self.kind = kind
        if config is not None and not isinstance(config, PoseFilterConfig):
            config = PoseFilterConfig(position_std=config.position_std, rotation_std=config.rotation_std)
        self.config = config or PoseFilterConfig()
        self.translation_model = AdaptiveAcceleration(self.config.translation)
        self.angular_model = AdaptiveAcceleration(self.config.angular)
        self.last_time = None
        self.update_count = 0

    def _normalize_ekf(self):
        norm = np.linalg.norm(self.angular[:4])
        q = self.angular[:4]/norm
        self.angular[:4] = q
        reset = np.eye(10)
        reset[:4, :4] = (np.eye(4)-np.outer(q, q))/norm
        self.angular_cov = reset@self.angular_cov@reset.T

    def _propagate(self, dt):
        cfg = self.config
        f, q = self.translation_model.transition(dt)
        self.position = f@self.position
        self.position_cov = f@self.position_cov@f.T+q
        f_correlated, q_correlated = self.angular_model.transition(dt)
        if self.kind == 'KF':
            self.angular = f_correlated@self.angular
            self.angular_cov = f_correlated@self.angular_cov@f_correlated.T+q_correlated
        elif self.kind == 'EKF':
            self.angular, f = quaternion_transition(self.angular, dt, self.angular_model.tau)
            g = np.zeros((10, 9))
            g[:4, :3] = .5*qright(self.angular[:4])[:, 1:]
            g[4:, 3:] = np.eye(6)
            self.angular_cov = f@self.angular_cov@f.T+g@q_correlated@g.T
            self._normalize_ekf()
        else:
            omega, alpha = self.angular[3:6].copy(), self.angular[6:].copy()
            velocity, position, retention = motion_coefficients(dt, self.angular_model.tau)
            f = eskf_transition(omega, alpha, dt, self.angular_model.tau)
            self.rotation = Rotation.from_rotvec(dt*omega+position*alpha)*self.rotation
            self.angular[3:6] += velocity*alpha
            self.angular[6:] *= retention
            self.angular_cov = f@self.angular_cov@f.T+q_correlated

    def update(self, observation):
        if self.last_time is not None and observation.time <= self.last_time:
            raise ValueError('One real observation per increasing timestamp')
        cfg = self.config
        translation_innovation = translation_s = angular_innovation = angular_s = None
        if self.last_time is None:
            self.position = np.r_[observation.position, np.zeros(6)]
            self.position_cov = np.diag(np.repeat([cfg.position_std**2, .25, cfg.translation.initial_std**2], 3))
            self.reference = observation.rotation
            self.previous_chart = np.zeros(3)
            if self.kind == 'EKF':
                self.angular = np.r_[observation.quaternion, np.zeros(6)]
                g = .5*qright(observation.quaternion)[:, 1:]
                self.angular_cov = np.zeros((10, 10))
                self.angular_cov[:4, :4] = cfg.rotation_std**2*g@g.T
                self.angular_cov[4:7, 4:7] = np.eye(3)
                self.angular_cov[7:, 7:] = cfg.angular.initial_std**2*np.eye(3)
            else:
                self.angular = np.zeros(9)
                self.rotation = observation.rotation
                self.angular_cov = np.diag(np.repeat([cfg.rotation_std**2, 1., cfg.angular.initial_std**2], 3))
        else:
            self._propagate(observation.time-self.last_time)
            h = np.eye(9)[:3]
            translation_innovation = observation.position-self.position[:3]
            translation_s = h@self.position_cov@h.T+np.eye(3)*cfg.position_std**2
            delta, self.position_cov = correct(self.position_cov, h,
                translation_innovation, np.eye(3)*cfg.position_std**2)
            self.position += delta
            if self.kind == 'KF':
                chart = (observation.rotation*self.reference.inv()).as_rotvec()
                angle = np.linalg.norm(chart)
                if angle > 1e-9:
                    options = [chart+2*np.pi*i*chart/angle for i in [-2, -1, 0, 1, 2]]
                    chart = min(options, key=lambda v: np.linalg.norm(v-self.previous_chart))
                self.previous_chart = chart.copy()
                angular_innovation = chart-self.angular[:3]
                angular_s = h@self.angular_cov@h.T+np.eye(3)*cfg.rotation_std**2
                delta, self.angular_cov = correct(self.angular_cov, h,
                    angular_innovation, np.eye(3)*cfg.rotation_std**2)
                self.angular += delta
            elif self.kind == 'EKF':
                q = observation.quaternion.copy()
                if q@self.angular[:4] < 0:
                    q *= -1
                hq = np.eye(10)[:4]
                g = .5*qright(self.angular[:4])[:, 1:]
                predicted_rotation = Rotation.from_quat(self.angular[:4][[1, 2, 3, 0]])
                angular_innovation = (observation.rotation*predicted_rotation.inv()).as_rotvec()
                tangent = np.zeros((3, 10))
                tangent[:, :4] = 4*g.T
                angular_s = tangent@self.angular_cov@tangent.T+np.eye(3)*cfg.rotation_std**2
                noise = cfg.rotation_std**2*g@g.T+1e-12*np.eye(4)
                delta, self.angular_cov = correct(self.angular_cov, hq, q-self.angular[:4], noise)
                self.angular += delta
                self._normalize_ekf()
            else:
                innovation = (observation.rotation*self.rotation.inv()).as_rotvec()
                angular_innovation = innovation
                angular_s = h@self.angular_cov@h.T+np.eye(3)*cfg.rotation_std**2
                delta, self.angular_cov = correct(self.angular_cov, h, innovation,
                                                   np.eye(3)*cfg.rotation_std**2)
                self.rotation = Rotation.from_rotvec(delta[:3])*self.rotation
                self.angular[3:] += delta[3:]
                reset = np.eye(9)
                reset[:3, :3] = left_jacobian(delta[:3])
                self.angular_cov = reset@self.angular_cov@reset.T
            self.position_cov = .5*(self.position_cov+self.position_cov.T)
            self.angular_cov = .5*(self.angular_cov+self.angular_cov.T)
        self.translation_model.observe(observation.time, self.position[6:], translation_innovation, translation_s)
        self.angular_model.observe(observation.time, self.angular[-3:], angular_innovation, angular_s)
        self.last_time = observation.time
        self.update_count += 1

    def pose(self, time=None):
        if self.kind == 'KF':
            r = Rotation.from_rotvec(self.angular[:3])*self.reference
        elif self.kind == 'EKF':
            r = Rotation.from_quat(self.angular[:4][[1, 2, 3, 0]])
        else:
            r = self.rotation
        return Pose(self.last_time if time is None else time, self.position[:3], r.as_quat()[[3, 0, 1, 2]])

    def snapshot(self, horizon=1.):
        if self.last_time is None:
            raise ValueError('No observations')
        return FrozenPoseFilter(self, horizon)
