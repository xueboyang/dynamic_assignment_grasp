from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


UR5_HOME = np.array([0., -1.57, 1.57, -1.57, -1.57, 0.])
# Wrist rotation about tool Z keeps TCP position fixed and aligns the finger
# closing axis perpendicular to conveyor +Y for both opposing arm bases.
UR5_READY = UR5_HOME + np.array([0., 0., 0., 0., 0., np.pi/2])
# Estun iER7-910-MI with straight parallel-jaw gripper on flange (TCP pointing
# straight down -Z at local pos [0.422, 0.0, 0.664] m, well inside joint limits).
ER7_READY = np.array([0., -0.15, 0.20, 0., 1.5208, 0.])


def transform(rotation, translation):
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


class SerialArm:
    """Product of exponentials calibrated from USD joint frames at reference q.

    axes and points are in WORLD coordinates at q_ref; home is world TCP pose.
    This avoids assuming URDF base/tool offsets match a hardcoded DH model.
    """
    def __init__(self, axes, points, home, q_ref, limits):
        self.axes = np.asarray(axes, float)
        self.points = np.asarray(points, float)
        self.home = np.asarray(home, float)
        self.q_ref = np.asarray(q_ref, float)
        self.limits = limits

    def fk(self, q):
        t = np.eye(4)
        for axis, point, angle in zip(self.axes, self.points, np.asarray(q)-self.q_ref):
            r = Rotation.from_rotvec(axis * angle).as_matrix()
            t = t @ transform(r, point-r @ point)
        return t @ self.home

    def fk_and_jacobian(self, q):
        """World TCP and geometric Jacobian for this calibrated joint state."""
        t = np.eye(4)
        axes, points = [], []
        for axis, point, angle in zip(self.axes, self.points, np.asarray(q)-self.q_ref):
            axes.append(t[:3, :3] @ axis)
            points.append(t[:3, :3] @ point+t[:3, 3])
            r = Rotation.from_rotvec(axis*angle).as_matrix()
            t = t @ transform(r, point-r @ point)
        tcp = t @ self.home
        linear = np.cross(np.asarray(axes), tcp[:3, 3]-np.asarray(points)).T
        return tcp, np.vstack([linear, np.asarray(axes).T])

    def link_points(self, q):
        """World joint origins followed by TCP, for capsule coordination proxies."""
        t = np.eye(4)
        points = []
        for axis, point, angle in zip(self.axes, self.points, np.asarray(q)-self.q_ref):
            points.append(t[:3, :3] @ point + t[:3, 3])
            r = Rotation.from_rotvec(axis*angle).as_matrix()
            t = t @ transform(r, point-r @ point)
        points.append((t @ self.home)[:3, 3])
        return np.asarray(points)

    def geometry_batch(self, q, with_links=True):
        """Vectorized PoE over all poses; only the joint-chain loop remains.

        q: (..., dof). Returns (..., 4, 4) and optionally (..., dof+1, 3).
        No Python loop over time slices and no change to the IK solver.
        """
        q = np.asarray(q, float)
        if q.ndim < 1 or q.shape[-1] != len(self.q_ref):
            raise ValueError('Batch joint positions must end in the arm dof')
        shape = q.shape[:-1]
        flat = q.reshape(-1, len(self.q_ref))
        if not len(flat):
            return np.empty(shape+(4, 4)), np.empty(shape+(len(self.q_ref)+1, 3)) if with_links else None
        t = np.broadcast_to(np.eye(4), (len(flat), 4, 4)).copy()
        points = []
        for joint, (axis, point) in enumerate(zip(self.axes, self.points)):
            if with_links:
                points.append(np.einsum('nij,j->ni', t[:, :3, :3], point)+t[:, :3, 3])
            r = Rotation.from_rotvec((flat[:, joint]-self.q_ref[joint])[:, None]*axis).as_matrix()
            motion = np.broadcast_to(np.eye(4), t.shape).copy()
            motion[:, :3, :3] = r
            motion[:, :3, 3] = point-np.einsum('nij,j->ni', r, point)
            t = t @ motion
        tcp = t @ self.home
        if with_links:
            points.append(tcp[:, :3, 3])
        return tcp.reshape(shape+(4, 4)), np.stack(points, axis=1).reshape(shape+(len(self.q_ref)+1, 3)) if with_links else None

    def fk_batch(self, q):
        return self.geometry_batch(q, with_links=False)[0]

    def link_points_batch(self, q):
        return self.geometry_batch(q, with_links=True)[1]

    def ik(self, target, seed):
        # GPU candidate generation never needs the CPU optimization stack.
        from scipy.optimize import least_squares
        def error(q):
            actual = self.fk(q)
            dr = Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()
            return np.r_[actual[:3, 3]-target[:3, 3], 0.25*dr]
        result = least_squares(error, np.clip(seed, self.limits.lower+1e-8, self.limits.upper-1e-8),
                               bounds=(self.limits.lower, self.limits.upper), max_nfev=100,
                               ftol=1e-9, xtol=1e-9, gtol=1e-9)
        actual = self.fk(result.x)
        if (np.linalg.norm(actual[:3, 3]-target[:3, 3]) > 0.001
                or np.linalg.norm(Rotation.from_matrix(target[:3, :3] @ actual[:3, :3].T).as_rotvec()) > 0.01):
            raise ValueError("Unreachable TCP pose or IK branch failure")
        return result.x

@dataclass
class Limits:
    lower: np.ndarray
    upper: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    jerk: np.ndarray

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            setattr(self, name, np.asarray(getattr(self, name), dtype=float))
        n = self.lower.size
        if any(getattr(self, k).shape != (n,) for k in self.__dataclass_fields__):
            raise ValueError("Limit arrays must have matching shapes")
        if (not all(np.all(np.isfinite(getattr(self, k))) for k in self.__dataclass_fields__)
                or np.any(self.lower >= self.upper)
                or any(np.any(getattr(self, k) <= 0) for k in ('velocity', 'acceleration', 'jerk'))):
            raise ValueError("Invalid joint limits")
