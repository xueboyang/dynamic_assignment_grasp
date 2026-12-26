"""Choose cube-equivalent TCP orientations using IK and target sphere clearance."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class GraspCandidate:
    yaw_deg: int
    joint_travel_time: float
    initial_rotation_deg: float
    jaw_motion_alignment: float
    minimum_pregrasp_time_s: float
    q_pregrasp: np.ndarray
    q_grasp: np.ndarray
    q_lift: np.ndarray
    spheres: np.ndarray


def minimum_joint_move_time(q0, q1, limits):
    """Rest-to-rest minimum time per joint under velocity/acceleration bounds."""
    delta = np.abs(np.asarray(q1, dtype=float)-np.asarray(q0, dtype=float))
    velocity = np.asarray(limits.velocity, dtype=float)
    acceleration = np.asarray(limits.acceleration, dtype=float)
    ramp = velocity*velocity/acceleration
    time = np.where(delta >= ramp,
                    delta/velocity+velocity/acceleration,
                    2.*np.sqrt(delta/acceleration))
    return float(np.max(time))


def perpendicular_jaw_orientations(conveyor_direction=(0., 1., 0.)):
    """Return down-facing rotations with TCP X perpendicular to belt motion."""
    motion = np.asarray(conveyor_direction, dtype=float)
    motion /= np.linalg.norm(motion)
    approach = np.array([0., 0., -1.])
    jaw = np.cross(approach, motion)
    jaw /= np.linalg.norm(jaw)
    result = []
    for sign in (1., -1.):
        x_axis = sign*jaw
        y_axis = np.cross(approach, x_axis)
        result.append(np.column_stack((x_axis, y_axis, approach)))
    return tuple(result)


def _axis_blocked(origin_xy, axis_xy, perp_xy, neighbors, axial_clearance, lateral_clearance):
    if not neighbors:
        return False
    for pos in neighbors:
        rel = np.asarray(pos, dtype=float)[:2] - origin_xy
        if abs(float(np.dot(rel, axis_xy))) < axial_clearance and abs(float(np.dot(rel, perp_xy))) < lateral_clearance:
            return True
    return False


def grasp_candidates(item, model, q0, approach_height, lift_height, sphere_fk, *, direct=False,
                     conveyor_direction=(0., 1., 0.), jaw_alignment_tolerance=.1,
                     neighbor_positions=None, side_clearance_m=.18, side_lateral_m=.12):
    original = np.asarray(item['selected_target']['tcp_transform'], dtype=float)
    initial_rotation = model.fk(q0)[:3, :3]
    motion = np.asarray(conveyor_direction, dtype=float)
    motion /= np.linalg.norm(motion)
    motion_xy = motion[:2]
    perp_xy = np.array([-motion_xy[1], motion_xy[0]], dtype=float)
    origin_xy = original[:2, 3]
    perp_blocked = _axis_blocked(origin_xy, perp_xy, motion_xy, neighbor_positions, side_clearance_m, side_lateral_m)
    para_blocked = _axis_blocked(origin_xy, motion_xy, perp_xy, neighbor_positions, .16, .10)
    prefer_parallel = perp_blocked and not para_blocked
    valid = []
    configs = []
    yaws = []
    for yaw in (0, 90, -90, 180):
        target = original.copy()
        target[:3, :3] = original[:3, :3] @ Rotation.from_euler('z', yaw, degrees=True).as_matrix()
        # TCP X is the finger closing axis. Normally keep the jaw corridor open
        # along conveyor motion; rotate 90 deg when a side-by-side neighbor blocks ±X.
        alignment = abs(float(np.dot(target[:3, 0], motion)))
        yaws.append((yaw, target, alignment))
    if prefer_parallel:
        best = max(a for _, _, a in yaws)
        cutoff = min(1.-jaw_alignment_tolerance, best-1e-3)
        selected_yaws = [(yaw, target, a) for yaw, target, a in yaws if a >= cutoff]
    else:
        best = min(a for _, _, a in yaws)
        cutoff = max(jaw_alignment_tolerance, best+1e-3)
        selected_yaws = [(yaw, target, a) for yaw, target, a in yaws if a <= cutoff]
    for yaw, target, alignment in selected_yaws:
        pregrasp = target.copy()
        pregrasp[2, 3] += approach_height
        lift = target.copy()
        lift[2, 3] += lift_height
        try:
            if direct:
                try:
                    q_grasp = model.ik(target, q0)
                except ValueError:
                    # A nearby IK seed improves branch discovery; it does not
                    # impose a pregrasp waypoint on the MPC trajectory.
                    q_grasp = model.ik(target, model.ik(pregrasp, q0))
                q_pre = q_grasp
            else:
                q_pre = model.ik(pregrasp, q0)
                q_grasp = model.ik(target, q_pre)
            q_lift = model.ik(lift, q_grasp)
        except ValueError:
            continue
        path = (q0, q_pre, q_grasp, q_lift)
        time = sum(minimum_joint_move_time(a, b, model.limits) for a, b in zip(path, path[1:]))
        reach_time = minimum_joint_move_time(q0, q_pre, model.limits)
        angle = float(np.degrees(Rotation.from_matrix(initial_rotation.T @ target[:3,:3]).magnitude()))
        valid.append((yaw, time, angle, alignment, reach_time, q_pre.copy(), q_grasp.copy(), q_lift.copy()))
        configs.extend((q_pre, q_grasp, q_lift))
    if not valid:
        return []
    balls = sphere_fk(item['robot_id'], np.stack(configs))
    return sorted((GraspCandidate(*data, balls[3*i:3*i+3]) for i, data in enumerate(valid)),
                  key=lambda c: (c.joint_travel_time, c.initial_rotation_deg))


def pair_clearance(item, candidate, other, other_candidate, interaction_window):
    if (item['robot_id'] == other['robot_id']
            or abs(item['grasp_time']-other['grasp_time']) > interaction_window+1e-6):
        return math.inf
    # Compare pregrasp, grasp and lift endpoints of concurrent interceptions.
    # Dynamic trajectory collision evaluation remains the responsibility of MPC.
    a = candidate.spheres
    b = other_candidate.spheres
    gap = (np.linalg.norm(a[:,:,None,:3]-b[:,None,:,:3], axis=-1)
           - a[:,:,None,3] - b[:,None,:,3])
    return float(gap.min())


def select_orientations(candidates, fixed, interaction_window, beam_width=32):
    # Retain several partial solutions to resolve coupled yaw choices without 4^N growth.
    # Prefer all feasible assignments, then minimum joint travel lower bound.
    states = [(0, 0., [], [])]
    for item, options in candidates:
        expanded = []
        for missed, travel, chosen, rejected in states:
            peers = fixed + chosen
            for candidate in options:
                clearance = min((pair_clearance(item, candidate, other, other_candidate, interaction_window)
                                 for other, other_candidate in peers), default=math.inf)
                if clearance < 0.:
                    continue
                expanded.append((missed, travel+candidate.joint_travel_time,
                                 chosen+[(item,candidate)], rejected))
            expanded.append((missed+1, travel, chosen, rejected+[item]))
        states = sorted(expanded, key=lambda row: row[:2])[:beam_width]
    _, _, chosen, rejected = states[0]
    result = []
    for item, candidate in chosen:
        clearance = min((pair_clearance(item, candidate, other, other_candidate, interaction_window)
                         for other, other_candidate in fixed+chosen
                         if other['task_id'] != item['task_id']), default=math.inf)
        result.append((item, candidate, clearance if math.isfinite(clearance) else None))
    return result, rejected


def apply_orientation(item, candidate, clearance):
    turn = Rotation.from_euler('z', candidate.yaw_deg, degrees=True).as_matrix()
    def rotate(target):
        matrix = np.asarray(target['tcp_transform'], dtype=float).copy()
        matrix[:3,:3] = matrix[:3,:3] @ turn
        rotation = Rotation.from_matrix(matrix[:3,:3])
        return dict(target, tcp_transform=matrix.tolist(),
                    tcp_quaternion_wxyz=rotation.as_quat()[[3,0,1,2]].tolist(),
                    tcp_rpy_rad=rotation.as_euler('xyz').tolist())
    item['selected_target'] = rotate(item['selected_target'])
    item['candidate_targets'] = [rotate(target) for target in item['candidate_targets']]
    item['grasp_orientation_selection'] = dict(yaw_offset_deg=candidate.yaw_deg,
        initial_rotation_error_deg=candidate.initial_rotation_deg,
        joint_travel_time_lower_bound_s=candidate.joint_travel_time,
        minimum_pregrasp_time_s=candidate.minimum_pregrasp_time_s,
        jaw_motion_alignment=candidate.jaw_motion_alignment,
        partner_target_clearance_m=clearance)
