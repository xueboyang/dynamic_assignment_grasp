"""Symmetry-aware 4DoF/6DoF grasp targets for an unmarked cube.

All poses are in WORLD coordinates (metres, radians). TCP +Z never points up;
TCP X is the finger closing axis. This is a pose mapping, not a learned
model or a motion/IK/collision feasibility predictor.
"""
from itertools import permutations, product
import numpy as np
from scipy.spatial.transform import Rotation

from .transforms import transform
from ..prediction.types import Pose


def cube_rotational_symmetries():
    """Return the 24 proper signed-axis permutations of an unmarked cube."""
    rotations = []
    for permutation in permutations(range(3)):
        for signs in product((-1., 1.), repeat=3):
            rotation = np.eye(3)[:, permutation] * np.asarray(signs)
            if np.linalg.det(rotation) > 0:
                rotations.append(rotation)
    return np.array(rotations)


_CUBE_ROTATIONS = cube_rotational_symmetries()
_CUBE_ROTATIONS.setflags(write=False)


class GraspPosePredictor:
    """Select vertical 4DoF or nearest-top-face 6DoF cube grasp geometry.

    ``height_offset`` is measured above the object CENTRE along world +Z.
    The default 5 mm matches the current scene; it is not a surface offset.
    Input orientation is wxyz by default, or explicit ``orientation_format='rpy'``
    for [roll, pitch, yaw] with R = Rz(yaw) Ry(pitch) Rx(roll).
    ``max_tilt`` is the maximum TCP +Z angle from world -Z, in [0, pi/2].
    This optional robot limit REJECTS an excessive tilt, rather than rotating
    a cube-aligned target away from its grasp face. It is inactive by default.
    All six faces and 24 proper rotations of the unmarked cube are equivalent.
    ``mode='4dof'`` projects the selected closing direction onto world XY.
    ``mode='6dof'`` (default) retains the selected face's full 3D orientation.
    ``max_tilt`` only affects the 6DoF branch.
    """

    def __init__(self, height_offset=0.005, max_tilt=np.pi/2, *, mode='6dof'):
        if mode not in ('4dof', '6dof'):
            raise ValueError("mode must be '4dof' or '6dof'")
        self.mode = mode
        offset = np.asarray(height_offset, dtype=float)
        if offset.shape != () or not np.isfinite(offset) or offset < 0:
            raise ValueError('height_offset must be a finite nonnegative scalar')
        self.height_offset = float(offset)
        tilt = np.asarray(max_tilt, dtype=float)
        if tilt.shape != () or not np.isfinite(tilt) or not 0 <= tilt <= np.pi/2:
            raise ValueError('max_tilt must be a finite scalar in [0, pi/2] radians')
        self.max_tilt = float(tilt)

    def predict_transform(self, object_position, object_orientation, *, orientation_format='wxyz'):
        """Return a 4x4 world-to-TCP pose usable by SerialArm.ik.

        Enumerate R_object @ S for all 24 cube symmetries; choose the approach
        closest to world -Z, then the frame closest to diag(1,-1,-1). World-frame
        lexicographic tie-breaking avoids dependence on object axis labels.
        4DoF then projects the selected closing direction into XY; 6DoF keeps
        the cube-aligned orientation. No initial orientation/history is needed.
        """
        position = np.asarray(object_position, dtype=float)
        orientation = np.asarray(object_orientation, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('object_position must be a finite world-frame 3-vector')
        if orientation_format == 'wxyz':
            if orientation.shape != (4,) or not np.isfinite(orientation).all():
                raise ValueError('object_orientation must be a finite wxyz quaternion')
            # Scale before normalizing to avoid overflow with large inputs.
            scale = np.max(np.abs(orientation))
            if scale == 0:
                raise ValueError('object quaternion must be nonzero')
            quaternion = orientation / scale
            quaternion /= np.linalg.norm(quaternion)
            rotation = Rotation.from_quat(quaternion[[1, 2, 3, 0]])
        elif orientation_format == 'rpy':
            if orientation.shape != (3,) or not np.isfinite(orientation).all():
                raise ValueError('object_orientation must be finite [roll, pitch, yaw] radians')
            rotation = Rotation.from_euler('xyz', orientation)
        else:
            raise ValueError("orientation_format must be 'wxyz' or 'rpy'")

        cube_axes = self._canonical_cube_rotation(rotation.as_matrix())
        if self.mode == '4dof':
            axes = self._rotation_4dof(cube_axes)
        else:
            axes = self._rotation_6dof(cube_axes)
        target_position = position + np.array([0., 0., self.height_offset])
        return transform(axes, target_position)

    def predict_transforms_batch(self, object_positions, object_quaternions, *, return_valid=False):
        """Map N saved object poses to N TCP matrices in a single batch.

        The 24 symmetries, downward-first rule, reference score and tie-breaking
        match the scalar method. return_valid permits task-wise tilt rejection
        without discarding other valid tasks in the same batch.
        """
        positions = np.asarray(object_positions, dtype=float)
        quaternions = np.asarray(object_quaternions, dtype=float)
        if (positions.ndim != 2 or positions.shape[1:] != (3,)
                or quaternions.shape != (len(positions), 4)
                or not np.all(np.isfinite(positions)) or not np.all(np.isfinite(quaternions))):
            raise ValueError('Expected finite object positions (N,3) and wxyz quaternions (N,4)')
        count = len(positions)
        if not count:
            matrices, valid = np.empty((0, 4, 4)), np.empty(0, dtype=bool)
            return (matrices, valid) if return_valid else matrices
        scale = np.max(np.abs(quaternions), axis=1)
        if np.any(scale == 0):
            raise ValueError('Object quaternion must be nonzero')
        normalized = quaternions/scale[:, None]
        normalized /= np.linalg.norm(normalized, axis=1)[:, None]
        object_axes = Rotation.from_quat(normalized[:, [1, 2, 3, 0]]).as_matrix()
        axes = self._canonical_cube_rotations_batch(object_axes)
        valid = np.ones(count, dtype=bool)
        if self.mode == '4dof':
            x_axis = axes[:, :, 0].copy()
            x_axis[:, 2] = 0.
            x_axis /= np.linalg.norm(x_axis, axis=1)[:, None]
            z_axis = np.broadcast_to([0., 0., -1.], (count, 3))
            axes = np.stack((x_axis, np.cross(z_axis, x_axis), z_axis), axis=2)
        else:
            approach = axes[:, :, 2]
            tilt = np.arctan2(np.linalg.norm(approach[:, :2], axis=1), -approach[:, 2])
            valid = tilt <= self.max_tilt+1e-10
            if not return_valid and not np.all(valid):
                raise ValueError('No cube-aligned grasp face satisfies max_tilt')
        matrices = np.tile(np.eye(4), (count, 1, 1))
        matrices[:, :3, :3] = axes
        matrices[:, :3, 3] = positions+[0., 0., self.height_offset]
        return (matrices, valid) if return_valid else matrices

    @staticmethod
    def _canonical_cube_rotations_batch(object_axes):
        candidates = object_axes[:, None, :, :] @ _CUBE_ROTATIONS[None, :, :, :]
        vertical = candidates[:, :, 2, 2]
        eligible = np.isclose(vertical, vertical.min(axis=1, keepdims=True), atol=1e-10, rtol=0)
        scores = np.einsum('nkij,ij->nk', candidates, np.diag([1., -1., -1.]))
        best = np.max(np.where(eligible, scores, -np.inf), axis=1, keepdims=True)
        eligible &= np.isclose(scores, best, atol=1e-10, rtol=0)
        selected = np.argmax(eligible, axis=1)
        # Only genuine score ties need the original world-frame lexicographic
        # rule. Ordinary candidates are selected entirely with array operations.
        for row in np.flatnonzero(eligible.sum(axis=1) > 1):
            selected[row] = min(np.flatnonzero(eligible[row]),
                key=lambda column: tuple(np.round(candidates[row, column], 12).flat))
        return candidates[np.arange(len(object_axes)), selected].copy()

    @staticmethod
    def _canonical_cube_rotation(object_axes):
        candidates = object_axes @ _CUBE_ROTATIONS
        vertical = candidates[:, 2, 2]
        candidates = candidates[np.isclose(vertical, vertical.min(), atol=1e-10, rtol=0)]
        reference = np.diag([1., -1., -1.])
        scores = np.einsum('nij,ij->n', candidates, reference)
        candidates = candidates[np.isclose(scores, scores.max(), atol=1e-10, rtol=0)]
        return min(candidates, key=lambda r: tuple(np.round(r, 12).flat)).copy()

    @staticmethod
    def _rotation_4dof(cube_axes):
        z_axis = np.array([0., 0., -1.])
        x_axis = cube_axes[:, 0].copy()
        x_axis[2] = 0.
        # The most vertical face normal has |Z| >= 1/sqrt(3), so its
        # perpendicular closing axis cannot be vertical or have a zero XY norm.
        x_axis /= np.linalg.norm(x_axis)
        return np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))

    def _rotation_6dof(self, axes):
        approach = axes[:, 2]
        tilt = np.arctan2(np.linalg.norm(approach[:2]), -approach[2])
        if tilt > self.max_tilt+1e-10:
            raise ValueError('No cube-aligned grasp face satisfies max_tilt')
        return axes

    def predict(self, object_position, object_orientation, *, orientation_format='wxyz'):
        """Return np.ndarray [x, y, z, roll, pitch, yaw] in metres/radians.

        RPY uses Rz(yaw) Ry(pitch) Rx(roll), matching SciPy lower-case xyz.
        Equivalent Euler angles may differ by 2*pi; use predict_transform
        or predict_pose when interpolating rotations.
        """
        target = self.predict_transform(object_position, object_orientation,
                                        orientation_format=orientation_format)
        return np.r_[target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_euler('xyz')]

    def predict_pose(self, object_pose: Pose) -> Pose:
        """Accept Scene.observe/PosePredictor output; preserve its timestamp."""
        target = self.predict_transform(object_pose.position, object_pose.quaternion)
        quaternion = Rotation.from_matrix(target[:3, :3]).as_quat()[[3, 0, 1, 2]]
        return Pose(object_pose.time, target[:3, 3], quaternion)


# Keep the original import name; its behavior now includes roll and pitch.
TopDownGraspPredictor = GraspPosePredictor


def predict_grasp_pose(object_position, object_orientation, *, height_offset=0.005,
                       max_tilt=np.pi/2, mode='6dof', orientation_format='wxyz'):
    """Return TCP [x, y, z, roll, pitch, yaw] using mode '4dof' or '6dof'."""
    return GraspPosePredictor(height_offset, max_tilt, mode=mode).predict(
        object_position, object_orientation, orientation_format=orientation_format)
