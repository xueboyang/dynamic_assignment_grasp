"""Dedicated MR-STORM grasp & placement controller for Estun iER7-910-MI (ER7).

Key kinematic differences from UR5 handled explicitly here (keeping UR5's
GraspPlanner in controller.py completely untouched):
  1. Spherical wrist (joint_4 -Z, joint_5 +Y, joint_6 -Z) intersecting at a
     single wrist center 0.17 m above TCP (0.08 m flange + 0.09 m gripper TCP).
  2. Base rotation joint_1 has axis -Z (so azimuth = -q[0], opposite to UR5).
  3. Exact closed-form 6-DOF Pieper analytical IK (`er7_analytic_ik`) provides
     zero-numerical-IK joint-space guidance (`q_goal`) across intercept,
     descend, lift, transfer, and return_home so MPPI never whips the wrist.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .controller import GraspPlanner, errors


# Estun iER7-910-MI kinematic constants (meters) matching er7.urdf
_ER7_D1 = 0.391
_ER7_A1 = 0.04
_ER7_A2 = 0.43
_ER7_D_OFF = 0.04
_ER7_D4 = 0.445
_ER7_L_FORE = float(np.hypot(_ER7_D_OFF, _ER7_D4))
_ER7_PHI_FORE = float(np.arctan2(_ER7_D_OFF, _ER7_D4))
_ER7_TCP_Z = 0.17  # 0.08 m (link_6 -> flange) + 0.09 m (flange -> parallel-jaw TCP)

# Single-branch planning limits matching er7.urdf (full j1/j6 reach for multi-belt layouts, q5>0 non-flip)
_ER7_LOWER = np.array([-2.85, -1.20, -2.15, -1.30, 0.17, -3.75], dtype=float)
_ER7_UPPER = np.array([ 2.85,  2.10,  1.05,  1.30, 1.98,  3.75], dtype=float)
_ER7_BRANCH_WEIGHTS = np.array([1.8, 1.5, 1.2, 1.4, 1.0, 0.45], dtype=float)


def er7_analytic_ik(goal_local, q_cur, lower=None, upper=None, prefer_front=True):
    """Closed-form 6-DOF Pieper IK for Estun iER7-910-MI in its base frame.

    Returns the continuous, limit-safe, elbow-up joint vector (6,) closest to
    `q_cur`, or None if unreachable. Never invokes numerical IK.
    """
    lo = _ER7_LOWER if lower is None else np.asarray(lower, dtype=float)
    hi = _ER7_UPPER if upper is None else np.asarray(upper, dtype=float)
    q_cur = np.asarray(q_cur, dtype=float)
    margin = 0.03

    p_tcp = np.asarray(goal_local[:3, 3], dtype=float)
    R_tcp = np.asarray(goal_local[:3, :3], dtype=float)
    p_w = p_tcp - _ER7_TCP_Z * R_tcp[:, 2]

    az = float(np.arctan2(p_w[1], p_w[0]))
    base_list = (-az,) if prefer_front else (-az, -az + np.pi, -az - np.pi)
    q0_cands = []
    for base_q0 in base_list:
        for k in (-1, 0, 1):
            c = base_q0 + 2.0 * np.pi * k
            if lo[0] + margin <= c <= hi[0] - margin:
                q0_cands.append(c)
    if not q0_cands and prefer_front:
        for base_q0 in (-az + np.pi, -az - np.pi):
            for k in (-1, 0, 1):
                c = base_q0 + 2.0 * np.pi * k
                if lo[0] + margin <= c <= hi[0] - margin:
                    q0_cands.append(c)

    sols = []
    for q0 in q0_cands:
        wx1 = float(np.cos(q0) * p_w[0] - np.sin(q0) * p_w[1])
        wy1 = float(np.sin(q0) * p_w[0] + np.cos(q0) * p_w[1])
        if abs(wy1) > 1e-3:
            continue
        rx = wx1 - _ER7_A1
        rz = float(p_w[2]) - _ER7_D1
        d2 = rx * rx + rz * rz
        d = float(np.sqrt(d2))
        if d < abs(_ER7_A2 - _ER7_L_FORE) - 1e-4 or d > _ER7_A2 + _ER7_L_FORE + 1e-4:
            continue
        cos_delta = float(np.clip((d2 - _ER7_A2 * _ER7_A2 - _ER7_L_FORE * _ER7_L_FORE)
                                  / (2.0 * _ER7_A2 * _ER7_L_FORE), -1.0, 1.0))
        sin_delta_abs = float(np.sqrt(max(0.0, 1.0 - cos_delta * cos_delta)))
        theta = float(np.arctan2(rx, rz))
        for sign in (+1.0, -1.0):
            delta = float(np.arctan2(sign * sin_delta_abs, cos_delta))
            q2_raw = delta - 0.5 * np.pi + _ER7_PHI_FORE
            q2_opts = [q2_raw + 2.0 * np.pi * k for k in (-1, 0, 1)
                       if lo[2] + margin <= q2_raw + 2.0 * np.pi * k <= hi[2] - margin]
            if not q2_opts:
                continue
            q1_raw = theta - float(np.arctan2(_ER7_L_FORE * np.sin(delta),
                                              _ER7_A2 + _ER7_L_FORE * np.cos(delta)))
            q1_opts = [q1_raw + 2.0 * np.pi * k for k in (-1, 0, 1)
                       if lo[1] + margin <= q1_raw + 2.0 * np.pi * k <= hi[1] - margin]
            if not q1_opts:
                continue
            for q1 in q1_opts:
                for q2 in q2_opts:
                    R_0_3 = (Rotation.from_rotvec([0.0, 0.0, -q0]).as_matrix()
                             @ Rotation.from_rotvec([0.0, q1 + q2 + 0.5 * np.pi, 0.0]).as_matrix())
                    R_w = R_0_3.T @ R_tcp
                    cos_b = float(np.clip(R_w[2, 2], -1.0, 1.0))
                    sin_b_abs = float(np.sqrt(max(0.0, 1.0 - cos_b * cos_b)))
                    for w_sign in (+1.0, -1.0):
                        b = float(np.arctan2(w_sign * sin_b_abs, cos_b))
                        if abs(np.sin(b)) < 1e-4:
                            q3 = float(np.clip(q_cur[3], lo[3] + 0.05, hi[3] - 0.05))
                            R_rem = Rotation.from_rotvec([0.0, 0.0, q3]).as_matrix() @ R_w
                            if cos_b < 0.0:
                                R_rem = Rotation.from_rotvec([0.0, -np.pi, 0.0]).as_matrix() @ R_rem
                            q5 = -float(np.arctan2(R_rem[1, 0], R_rem[0, 0]))
                        else:
                            a = float(np.arctan2(R_w[1, 2] * w_sign, R_w[0, 2] * w_sign))
                            c = float(np.arctan2(R_w[2, 1] * w_sign, -R_w[2, 0] * w_sign))
                            q3 = -a
                            q5 = -c
                        q4 = b
                        if not (lo[4] + margin <= q4 <= hi[4] - margin):
                            continue
                        q3_opts = [q3 + 2.0 * np.pi * k for k in (-1, 0, 1)
                                   if lo[3] + margin <= q3 + 2.0 * np.pi * k <= hi[3] - margin]
                        q5_opts = [q5 + 2.0 * np.pi * k for k in (-2, -1, 0, 1, 2)
                                   if lo[5] + margin <= q5 + 2.0 * np.pi * k <= hi[5] - margin]
                        if not q3_opts or not q5_opts:
                            continue
                        q3_best = min(q3_opts, key=lambda v: abs(v - q_cur[3]))
                        q5_best = min(q5_opts, key=lambda v: abs(v - q_cur[5]))
                        sols.append(np.array([q0, q1, q2, q3_best, q4, q5_best], dtype=float))

    if not sols:
        return None

    def _score(q):
        dist = float(np.sum(_ER7_BRANCH_WEIGHTS * (q - q_cur) ** 2))
        # Prefer joint_4 near 0 (avoids 180-deg wrist flip) and joint_5 away from 0 singularity
        wrist_flip = 0.25 * float(q[3] ** 2)
        wrist_sing = 1.2 * max(0.0, 0.25 - abs(float(np.sin(q[4])))) ** 2
        # Prefer elbow-up branch (q2 > -0.7 keeps forearm above straight-down)
        elbow_pen = 4.0 if q[2] < -0.7 else 0.0
        # Penalize winding joint_6 far past +/-3.3 rad
        j6_wind = 0.15 * max(0.0, abs(float(q[5])) - 3.3) ** 2
        return dist + wrist_flip + wrist_sing + elbow_pen + j6_wind

    return min(sols, key=_score)


class ER7GraspPlanner(GraspPlanner):
    """MR-STORM controller specialized for Estun iER7-910-MI with parallel-jaw gripper."""

    def __init__(self, workspaces, layout, config, options, initial_states, hz, object_count, scene=None):
        er7_options = dict(options)
        er7_options['robot_model'] = 'er7'
        # Disable UR5-specific shoulder_lift_limits on ER7
        er7_options.pop('shoulder_lift_limits', None)
        self._jaw_flip_lock = {}
        super().__init__(workspaces, layout, config, er7_options, initial_states, hz, object_count, scene=scene)

    def _er7_joint_guide(self, name, goal_world, allow_jaw_flip=True, lock_key=None):
        """Compute exact closed-form 6-DOF ER7 joint target for a world TCP goal."""
        if not getattr(self, 'bases', None) or name not in self.bases or name not in getattr(self, 'states', {}):
            return None, goal_world
        q_cur = np.asarray(self.states[name][0], dtype=float)
        model = self.models[name]
        inv_base = np.linalg.inv(self.bases[name])
        candidates = [goal_world]
        if allow_jaw_flip:
            flipped = goal_world.copy()
            flipped[:3, :3] = goal_world[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            candidates.append(flipped)
        lo = np.maximum(np.asarray(model.limits.lower, dtype=float), _ER7_LOWER)
        hi = np.minimum(np.asarray(model.limits.upper, dtype=float), _ER7_UPPER)
        # Honor locked jaw orientation for this (robot, task, phase) to prevent 180-deg flip oscillation
        locked_idx = self._jaw_flip_lock.get(lock_key) if (allow_jaw_flip and lock_key is not None) else None
        if locked_idx is not None and locked_idx < len(candidates):
            cand = candidates[locked_idx]
            q_sol = er7_analytic_ik(inv_base @ cand, q_cur, lower=lo, upper=hi)
            if q_sol is not None:
                return q_sol, cand
        best_idx, best_q, best_goal, best_cost = None, None, goal_world, float('inf')
        cur_pose = self.poses.get(name) if getattr(self, 'poses', None) else None
        for idx, cand in enumerate(candidates):
            q_sol = er7_analytic_ik(inv_base @ cand, q_cur, lower=lo, upper=hi)
            if q_sol is None:
                continue
            cost = float(np.sum(_ER7_BRANCH_WEIGHTS * (q_sol - q_cur) ** 2)) + 0.25 * float(q_sol[3] ** 2)
            if cur_pose is not None:
                _, rot_e = errors(cur_pose, cand)
                cost += 1.2 * float(rot_e ** 2)
            if cost < best_cost:
                best_idx, best_cost, best_q, best_goal = idx, cost, q_sol, cand
        if allow_jaw_flip and lock_key is not None and best_idx is not None:
            if len(self._jaw_flip_lock) > 256:
                self._jaw_flip_lock.clear()
            self._jaw_flip_lock[lock_key] = best_idx
        return best_q, best_goal

    def _transit_waypoint(self, name, goal, *, r_min=.44, r_max=.52, z_min=.52, avoid_base=False):
        """ER7-native transit waypoint respecting joint_1 = -Z azimuth convention."""
        if not getattr(self, 'bases', None) or name not in self.bases or name not in self.poses:
            return goal
        cur_world = self.poses[name][:3, 3]
        goal_world = goal[:3, 3]
        base = self.bases[name]
        inv_base = np.linalg.inv(base)
        cur_local = (inv_base @ np.r_[cur_world, 1.0])[:3]
        goal_local = (inv_base @ np.r_[goal_world, 1.0])[:3]
        if float(np.linalg.norm(goal_world[:2] - cur_world[:2])) < 0.42:
            return goal
        if cur_local[2] >= z_min - 0.08:
            return goal
        az0 = float(np.arctan2(cur_local[1], cur_local[0]))
        r_cur = float(np.clip(np.hypot(cur_local[0], cur_local[1]), r_min, r_max))
        mid_local = np.array([float(np.cos(az0)) * r_cur, float(np.sin(az0)) * r_cur, z_min, 1.0])
        waypoint = self._closest_jaw_symmetric(name, goal)
        waypoint[:3, 3] = (base @ mid_local)[:3]
        return waypoint

    def _intercept_target(self, task, now):
        command = super()._intercept_target(task, now)
        name = task.robot_id
        phase = command['phase']
        goal = command['goal']
        allow_flip = phase in ('intercept', 'transfer', 'lift')
        lock_key = (name, getattr(task, 'task_id', id(task)), phase)
        q_goal, aligned_goal = self._er7_joint_guide(name, goal, allow_jaw_flip=allow_flip, lock_key=lock_key)
        if q_goal is not None:
            if allow_flip:
                command['goal'] = aligned_goal
                pos_e, rot_e = errors(self.poses[name], aligned_goal)
                command['position_error_m'] = pos_e
                command['rotation_error_rad'] = rot_e
            if phase in ('intercept', 'transfer'):
                # Strong closed-form guidance when far; lighter near target for crisp pose convergence
                w = 45.0 if (command['position_error_m'] > 0.06 or command['rotation_error_rad'] > 0.20) else 8.0
            elif phase in ('descend', 'lift'):
                w = 12.0
            else:
                w = 8.0
            command['q_goal'] = q_goal
            command['q_guide_weight'] = w
        return command

    def _avoid_goal(self, name, commands):
        """Hold current ER7 pose at safe clearance with calm joint guidance."""
        return self._in_place_standby(name, z_min=0.45)

    def _escape_goal(self, name, goal):
        """High-clearance upright pose directly above current ER7 azimuth to recover from MPC_HOLD."""
        if not getattr(self, 'bases', None) or name not in self.bases or name not in self.poses:
            return goal
        base = self.bases[name]
        cur_local = (np.linalg.inv(base) @ np.r_[self.poses[name][:3, 3], 1.0])[:3]
        az = float(np.arctan2(cur_local[1], cur_local[0]))
        esc_local = np.array([float(np.cos(az)) * 0.44, float(np.sin(az)) * 0.44, 0.58, 1.0])
        pose = self._closest_jaw_symmetric(name, goal)
        pose[:3, 3] = (base @ esc_local)[:3]
        return pose

    def _nudge_escape(self, name, width, failures=None, streak=0):
        """Smooth joint-space recovery pulling ER7 strictly inside limits toward ER7_READY."""
        q = np.array(self.states[name][0], dtype=float)
        model = self.models[name]
        lo = np.asarray(model.limits.lower, dtype=float) + 0.08
        hi = np.asarray(model.limits.upper, dtype=float) - 0.08
        target = np.clip(np.asarray(model.q_ref, dtype=float), lo, hi)
        if not (failures and 'environment_collision' in failures and streak >= 20):
            target[0] = float(np.clip(q[0], lo[0], hi[0]))
        step = np.clip(target - q, -0.045, 0.045)
        q_next = q + step
        dq_next = np.clip(step / max(self.observation_dt, 1e-3), -1.2, 1.2)
        self.states[name] = (q_next, dq_next)
        self.applied_widths[name] = width
        if self.scene is not None:
            self.scene.arms[name].command(q_next, dq_next)
            self.scene.arms[name].set_width(width)

    def control(self, frame, active, result):
        """Attach calm ER7 closed-form joint guidance to avoid/standby/return_home commands too."""
        # Let base control() run the full lifecycle; we intercept fleet.step via _attach_er7_guides
        orig_step = self.fleet.step

        def _guided_step(f, states, commands, stats):
            for name, cmd in commands.items():
                if cmd.get('q_goal') is None and name in self.bases and name in self.states:
                    phase = cmd.get('phase')
                    if phase in ('avoid', 'standby'):
                        # Hold current joint posture softly while yielding to DynamicObsCost
                        cmd['q_goal'] = np.asarray(self.states[name][0], dtype=float).copy()
                        cmd['q_guide_weight'] = 2.5
                    elif phase == 'return_home':
                        cmd['q_goal'] = np.asarray(self.models[name].q_ref, dtype=float).copy()
                        cmd['q_guide_weight'] = 10.0
                    else:
                        q_g, _ = self._er7_joint_guide(name, cmd['goal'], allow_jaw_flip=True)
                        if q_g is not None:
                            cmd['q_goal'] = q_g
                            cmd['q_guide_weight'] = 8.0
            return orig_step(f, states, commands, stats)

        self.fleet.step = _guided_step
        try:
            return super().control(frame, active, result)
        finally:
            self.fleet.step = orig_step
