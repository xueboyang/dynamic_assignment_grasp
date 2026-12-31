"""Clocked conveyor targets and feedback for the original MR-STORM solvers."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from scipy.spatial.transform import Rotation

from conveyor_scene.kinematics import Limits, SerialArm
from conveyor_scene.placement import CONVEYOR_DIRECTION
from .grasp_orientation import (grasp_candidates, minimum_joint_move_time,
                                perpendicular_jaw_orientations,
                                select_orientations, apply_orientation)
from .pick_place import PlacementState, release_goal, pre_place_goal, on_platform
from conveyor_scene.layout import build_placement_zones
from projects_root.experiments.utils.summarize_experiment import summarize_run
from projects_root.experiments.utils.timing_results import timing_rows
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.neighbor_pruning import NeighborPruning


def errors(actual, goal):
    position = np.linalg.norm(actual[:3, 3]-goal[:3, 3])
    rotation = Rotation.from_matrix(actual[:3, :3].T @ goal[:3, :3]).magnitude()
    return float(position), float(rotation)


def validate(config, options, hz):
    if config.uses_static_priority() and options.get('planning_mode', 'sync') != 'sync':
        raise ValueError('Static priority experiments require synchronous planning')
    if options.get('planning_mode', 'sync') not in ('sync', 'async'):
        raise ValueError('planning_mode must be sync or async')
    NeighborPruning(**options['neighbor_pruning'])
    if options.get('execution_mode', 'staged') not in ('staged', 'intercept_place'):
        raise ValueError('execution_mode must be staged or intercept_place')
    if options.get('execution_mode') == 'intercept_place':
        for key in ('placement_reserve_s', 'release_duration_s'):
            if not math.isfinite(options[key]) or options[key] <= 0:
                raise ValueError(f'Invalid {key}')
        if config.grasp_offset + 1e-9 < options['descent_duration']+options['close_duration']:
            raise ValueError('grasp_offset must cover descent_duration and close_duration')
        if config.task_duration-config.grasp_offset <= options['close_duration']+options['placement_reserve_s']:
            raise ValueError('Reserve time for closing, lifting, transferring and releasing')
    clearance_weight = options.get('intercept_clearance_weight', 0.)
    if not math.isfinite(clearance_weight) or clearance_weight < 0.:
        raise ValueError('intercept_clearance_weight must be nonnegative')
    ratio = options.get('static_priority_collision_ratio', 3.)
    if not math.isfinite(ratio) or ratio < 1.:
        raise ValueError('static_priority_collision_ratio must be at least one')
    deadline = options.get('descent_deadline')
    if deadline is not None:
        if not isinstance(deadline, dict) or set(deadline) != {'urgency_gain', 'deadline_gain'}:
            raise ValueError('descent_deadline requires urgency_gain and deadline_gain')
        for key, value in deadline.items():
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and nonnegative')
    for key in ('rotation_weight', 'position_weight', 'wta_trust',
                'smooth_acc_weight', 'stop_weight', 'null_space_weight'):
        if key in options:
            value = options[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be a finite nonnegative number')
    for key in ('pregrasp_tolerance_m', 'pregrasp_tolerance_rad', 'pregrasp_jaw_lateral_tolerance_m',
                'rotation_alpha', 'position_alpha', 'primitive_collision_activation_distance'):
        if key in options:
            value = options[key]
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be a finite positive number')
    if 'safety_margin' in options:
        margin = options['safety_margin']
        if not isinstance(margin, (int, float)) or isinstance(margin, bool) or not math.isfinite(margin) or margin <= 0:
            raise ValueError('safety_margin must be a finite positive number in metres')
    for key in ('iterations', 'particles', 'horizon'):
        if type(options[key]) is not int or options[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if options['particles'] < 10 or not 5 <= options['horizon'] < 100:
        raise ValueError('Use at least 10 particles and 5–99 steps for the CUDA rollout')
    for key in ('lift_height', 'approach_height', 'grasp_tolerance_m', 'grasp_tolerance_rad',
                'close_duration', 'descent_duration'):
        if not math.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f'Invalid {key}')
    if not options['descent_duration'] < config.grasp_offset < config.task_duration-options['close_duration']:
        raise ValueError('Allow time for approach, descent, closing and lift')
    if config.planning_lead <= 0 or config.prediction_horizon >= config.task_duration + config.post_task_wait:
        raise ValueError('Require positive planning lead and one pending assignment per arm')
    config.validate_sampling(hz)


class GraspPlanner:
    def __init__(self, workspaces, layout, config, options, initial_states, hz, object_count, scene=None):
        validate(config, options, hz)
        if not layout or not layout.get('belts'):
            raise ValueError('The source planner requires calibrated robot_workspaces.json and belt geometry')
        if len(workspaces) < 2:
            raise ValueError('MR-STORM multi-arm mode requires at least two UR5 arms')
        self.models = {}
        self.states = {}
        self.robot_model = str(options.get('robot_model', 'ur5')).lower()
        priority_order = config.resolve_static_priority_order(workspaces)
        self.options = dict(options, robot_model=self.robot_model, planning_mode=options.get('planning_mode', 'sync'),
                            static_priority_order=list(priority_order))
        self.requires_placement = options.get('execution_mode') == 'intercept_place'
        self.placement_states = {}
        self.placement_zones = (layout.get('placement_zones') or build_placement_zones(
            {name: data['base_pose'] for name, data in workspaces.items()})) if self.requires_placement else {}
        self.static_wait_avoidance = bool(priority_order and options.get('static_wait_avoidance', True))
        self.idle_wait_avoidance = bool(self.static_wait_avoidance or options.get('idle_wait_avoidance', False))
        self.options['static_wait_avoidance'] = self.static_wait_avoidance
        self.options['idle_wait_avoidance'] = bool(options.get('idle_wait_avoidance', False))
        self.wait_goals = {}
        self.bases = {}
        self.active_avoid_goals = {}
        self.hold_streaks = defaultdict(int)
        self.last_observation_wall = None
        self.observation_dt = 1/hz
        self.command_keys = {}
        self.applied_widths = {}
        self.observed_objects = {}
        self.lift_goals = {}
        self.grasp_baseline_z = {}
        self.physical_lift_candidates = set()
        self.scene = scene
        self.requests = {}
        self.selected_grasps = {}
        self.failed_pairs = {}
        self.records = []
        self.retry_delay = config.update_interval
        self.stats = {'system_stats': defaultdict(list)}
        for name, data in workspaces.items():
            required = {'axes', 'points', 'home', 'q_ref', 'joint_limits', 'base_pose'}
            if required - data.keys():
                raise ValueError(f'{name}: missing calibration fields {sorted(required-data.keys())}')
            self.bases[name] = np.array(data['base_pose'], float)
            model = SerialArm(data['axes'], data['points'], data['home'], data['q_ref'],
                              Limits(**data['joint_limits']))
            self.models[name] = model
            if self.idle_wait_avoidance:
                position = (self.bases[name] @ np.array([.22, -.18, .38, 1.]))[:3]
                ready = []
                for orientation in perpendicular_jaw_orientations(CONVEYOR_DIRECTION):
                    goal = np.eye(4)
                    goal[:3, :3] = orientation
                    goal[:3, 3] = position
                    try:
                        q = model.ik(goal, model.q_ref)
                    except ValueError:
                        continue
                    travel = float(np.max(np.abs(q-model.q_ref)/model.limits.velocity))
                    ready.append((travel, goal))
                if not ready:
                    if self.robot_model != 'ur5':
                        self.wait_goals[name] = model.home.copy()
                    else:
                        raise ValueError(f'{name}: no upright perpendicular wait orientation has IK')
                else:
                    self.wait_goals[name] = min(ready, key=lambda item: item[0])[1]
            initial = (initial_states or {}).get(name, {})
            self.states[name] = (np.array(initial.get('q', model.q_ref), float),
                                 np.array(initial.get('dq', np.zeros(6)), float))
            self.stats['agent_'+name] = defaultdict(list)
        radius = config.static_priority_conflict_radius_m
        self.conflict_neighbors = ({name: {other for other in self.bases if other != name
                                           and float(np.linalg.norm(self.bases[name][:3, 3]-self.bases[other][:3, 3])) <= radius+1e-6}
                                    for name in self.bases} if radius is not None else None)
        from .native import NativeFleet
        obstacles = list(layout['belts']) + list(self.placement_zones.values())
        self.fleet = NativeFleet(self.models, workspaces, obstacles, self.options, 1/hz, object_count)
        self.options['rotation_weight'] = self.fleet.effective_cost_options['pose_weight'][0]
        self.options['position_weight'] = self.fleet.effective_cost_options['pose_weight'][1]
        self.options['wta_trust'] = self.fleet.effective_cost_options['wta_trust']
        self.options['safety_margin'] = self.fleet.effective_cost_options['safety_margin']
        self.moving = set()

    def available(self, pair, now):
        return self.failed_pairs.get(pair, 0.) <= now+1e-6

    def cancel(self, task_id):
        self.requests.pop(task_id, None)
        self.selected_grasps.pop(task_id, None)
        self.lift_goals.pop(task_id, None)
        if hasattr(self, 'placement_states'):
            self.placement_states.pop(task_id, None)

    def update(self, assignments, revision, now):
        rejected = []
        candidates = []
        # Already dispatched tasks keep their previously chosen grasp geometry.
        updating = {item['task_id'] for item in assignments}
        fixed = [(self.requests[key], candidate) for key, candidate in self.selected_grasps.items()
                 if key not in updating and key in self.requests]
        for item in assignments:
            name = item['robot_id']
            task_id = item['task_id']
            if not (now <= item['task_start_time'] < item['grasp_time'] <= item['prediction_valid_until']+1e-6):
                rejected.append(dict(task_id=task_id, reason='INVALID_INTERCEPTION_TIME'))
                continue
            window = item.get('reachable_grasp_window')
            if window is not None and not (window[0]-1e-6 <= item['grasp_time'] <= window[1]+1e-6):
                rejected.append(dict(task_id=task_id, reason='GRASP_TIME_OUTSIDE_REACHABLE_WINDOW'))
                continue
            neighbors = []
            target_obs = self.observed_objects.get(item['object_id'])
            target_pred = np.asarray(item['selected_target']['object_position_m'], dtype=float)
            if target_obs is not None:
                delta = target_pred - target_obs.position
                for other_id, other_obs in self.observed_objects.items():
                    if other_id == item['object_id']:
                        continue
                    if float(np.linalg.norm(other_obs.position[:2]-target_obs.position[:2])) <= .45:
                        neighbors.append(other_obs.position + delta)
            options = grasp_candidates(item, self.models[name], self.states[name][0],
                                       self.options['approach_height'], self.options['lift_height'],
                                       self.fleet.target_spheres, direct=False,
                                       conveyor_direction=CONVEYOR_DIRECTION,
                                       neighbor_positions=neighbors)
            if not options:
                rejected.append(dict(task_id=task_id, reason='IK_UNREACHABLE'))
                self.failed_pairs[item['object_id'], name] = now+self.retry_delay
                continue
            available = (item['grasp_time']-self.options['descent_duration']
                         -self.options['close_duration']-now)
            feasible = [candidate for candidate in options
                        if candidate.minimum_pregrasp_time_s <= available+1e-9]
            if not feasible:
                rejected.append(dict(task_id=task_id, reason='GRASP_MOTION_TIME_INFEASIBLE'))
                self.failed_pairs[item['object_id'], name] = now+self.retry_delay
                continue
            options = feasible
            candidates.append((item, options))

        selected, conflicts = select_orientations(candidates, fixed,
            interaction_window=self.options['descent_duration']+self.options['close_duration'])
        for item in conflicts:
            rejected.append(dict(task_id=item['task_id'], reason='GRASP_TARGET_PAIR_COLLISION'))
            self.failed_pairs[item['object_id'], item['robot_id']] = now+self.retry_delay
        for item, candidate, clearance in selected:
            apply_orientation(item, candidate, clearance)
            task_id = item['task_id']
            item['trajectory_revision'] = revision
            item['trajectory_file'] = 'joint_trajectories.jsonl'
            self.requests[task_id] = item
            self.selected_grasps[task_id] = candidate
        return rejected

    def pace(self):
        if self.options['planning_mode'] == 'async':
            # Do not advance simulated/replay time faster than the controller's
            # observation clock while asynchronous solvers are running.
            now = perf_counter()
            if self.last_observation_wall is not None:
                sleep(max(0., self.observation_dt - (now - self.last_observation_wall)))
            self.last_observation_wall = perf_counter()

    def observe(self, frame):
        if self.scene is not None:
            self.states = {name: arm.state() for name, arm in self.scene.arms.items()}
        self.poses = {}
        self.observed_objects = {name: item.pose for name, item in frame.objects.items()}
        for name, model in self.models.items():
            q, dq = self.states[name]
            if q.shape != (6,) or dq.shape != (6,) or not np.isfinite([q, dq]).all():
                raise ValueError(f'{name}: invalid six-axis UR5 feedback')
            tcp = model.fk(q)
            self.poses[name] = tcp
            meta = dict(tphysics=frame.time, w_step=frame.frame)
            self.stats['agent_'+name]['link_target_poses'].append((meta, ({'tool0': (tcp[:3, 3],)},)))

    def _tracked_goal(self, item, observed):
        """Warp the planned TCP pose by the observed object displacement."""
        goal = np.array(item['selected_target']['tcp_transform'], dtype=float)
        if observed is None:
            return goal
        target = item['selected_target']
        goal[:3, 3] += observed.position - np.array(target['object_position_m'])
        predicted = Rotation.from_quat(np.asarray(target['object_quaternion_wxyz'])[[1, 2, 3, 0]])
        goal[:3, :3] = (observed.rotation * predicted.inv()).as_matrix() @ goal[:3, :3]
        return goal

    def _pose_reached(self, robot_id, goal, *, position_tol=None, rotation_tol=None):
        position, rotation = errors(self.poses[robot_id], goal)
        pos_limit = self.options['grasp_tolerance_m'] if position_tol is None else position_tol
        rot_limit = self.options['grasp_tolerance_rad'] if rotation_tol is None else rotation_tol
        return position <= pos_limit and rotation <= rot_limit

    def _latest_close(self, task):
        if getattr(self, 'requires_placement', False):
            return task.grasp_time-self.options['close_duration']
        return task.finish_time-self.options['close_duration']-self.observation_dt

    def after_grasp(self, task, observation, now):
        state = self.placement_states.get(task.task_id)
        if state is None:
            return None
        if observation is None:
            task.failure_reason = 'CARRIED_OBJECT_LOST'
            return False
        if state.phase == 'lift':
            width = self._actual_width(task.robot_id)
            state.lifted |= (.046 <= width <= .056 and
                             observation.pose.position[2]-state.baseline_z >= min(.03, .4*self.options['lift_height']))
            if state.lifted:
                self.physical_lift_candidates.add(task.task_id)
            if self._pose_reached(task.robot_id, state.lift_goal):
                if not state.lifted:
                    task.failure_reason = 'OBJECT_NOT_LIFTED'
                    return False
                state.phase = 'transfer'
        elif state.phase == 'transfer':
            if (state.pre_place_goal is not None and not state.pre_place_reached
                    and self._pose_reached(task.robot_id, state.pre_place_goal, position_tol=.045, rotation_tol=.25)):
                state.pre_place_reached = True
            if self._pose_reached(task.robot_id, state.release_goal):
                if (observation.pose.position[2] < self.placement_zones[task.robot_id]['surface_z_m']+.015
                        or np.linalg.norm(observation.pose.position[:2]-state.release_goal[:2,3]) > .075
                        or not .046 <= self._actual_width(task.robot_id) <= .056):
                    task.failure_reason = 'OBJECT_LOST_DURING_TRANSFER'
                    return False
                state.phase = 'release'
        elif state.release_started_at is not None:
            elapsed = now-state.release_started_at
            if (elapsed >= self.options['release_duration_s'] and self._actual_width(task.robot_id) >= .08
                    and on_platform(observation, self.placement_zones[task.robot_id], state.release_goal[:3,3])):
                return True
        return None

    def at_grasp(self, task, observation):
        now = observation.pose.time
        goal = self._tracked_goal(self.requests[task.task_id], observation.pose)
        reached = self._pose_reached(task.robot_id, goal)
        if getattr(self, 'requires_placement', False):
            if now < task.grasp_time-1e-6:
                return None
            if task.close_started_at is None:
                return False
            closed = now >= task.close_started_at+self.options['close_duration']-1e-6
            return bool(closed and reached)
        if task.close_started_at is not None:
            if now < task.close_started_at + self.options['close_duration'] - 1e-6:
                return None
            return reached

        # Keep tracking while the observed object is reachable and the existing
        # reservation still has time for closing and at least one lift step.
        latest_close = self._latest_close(task)
        if now > latest_close + 1e-6:
            return False
        if now >= latest_close - 1e-6 and not ((getattr(self, 'requires_placement', False) or task.approach_reached) and reached):
            return False
        return None

    def _intercept_target(self, task, now):
        item = self.requests[task.task_id]
        observed = self.observed_objects.get(task.object_id)
        low_goal = self._closest_jaw_symmetric(task.robot_id, np.array(item['selected_target']['tcp_transform'], dtype=float))
        pregrasp = low_goal.copy()
        pregrasp[2, 3] += self.options['approach_height']
        descent_start = task.grasp_time-self.options['close_duration']-self.options['descent_duration']
        close_start = task.grasp_time-self.options['close_duration']
        goal = pregrasp
        phase = 'intercept'
        if task.grasp_confirmed:
            state = self.placement_states.get(task.task_id)
            if state is None:
                lift = self._tracked_goal(item, observed)
                lift[2, 3] += self.options['lift_height']
                zone = self.placement_zones[task.robot_id]
                drop = release_goal(self.models[task.robot_id], zone, self.observed_objects, task.object_id,
                                    reference_rotation=lift[:3, :3])
                if drop is None:
                    task.failure_reason = 'NO_AVAILABLE_PLACEMENT_SLOT'
                    drop = lift.copy()
                hover = pre_place_goal(drop, zone)
                state = PlacementState(lift, drop, float(observed.position[2]) if observed else float(low_goal[2,3]-.005),
                                       pre_place_goal=hover)
                self.placement_states[task.task_id] = state
            phase = state.phase
            if phase == 'lift':
                goal = state.lift_goal
            elif phase == 'transfer' and state.pre_place_goal is not None and not state.pre_place_reached:
                goal = self._transit_waypoint(task.robot_id, state.pre_place_goal, avoid_base=True)
            else:
                goal = state.release_goal
        elif task.close_started_at is not None:
            phase = 'close'
            goal = low_goal
        elif now+1e-6 < descent_start:
            # Hold above the selected interception pose until the scheduled
            # descent interval begins.
            phase = 'intercept'
            avoid_base = bool(self.options.get('shoulder_lift_limits')) and self.robot_model == 'ur5'
            goal = self._transit_waypoint(task.robot_id, pregrasp, avoid_base=avoid_base) if descent_start-now > .35 else pregrasp
        elif now+1e-6 < close_start:
            if not getattr(task, 'descent_started', False):
                pre_pos_tol = self.options.get('pregrasp_tolerance_m', self.options['grasp_tolerance_m'])
                pre_rot_tol = self.options.get('pregrasp_tolerance_rad', self.options['grasp_tolerance_rad'])
                jaw_lat_tol = self.options.get('pregrasp_jaw_lateral_tolerance_m', .015)
                jaw_lat_err = abs(float(np.dot(self.poses[task.robot_id][:3, 3]-pregrasp[:3, 3], pregrasp[:3, 0])))
                if (not self._pose_reached(task.robot_id, pregrasp, position_tol=pre_pos_tol, rotation_tol=pre_rot_tol)
                        or jaw_lat_err > jaw_lat_tol):
                    task.approach_reached = False
                    task.failure_reason = 'PREGRASP_ARRIVAL_MISSED'
                else:
                    task.approach_reached = True
                    task.descent_started = True
            if task.failure_reason is None and close_start-now <= .25 and self._pose_reached(task.robot_id, low_goal):
                task.descent_reached = True
            phase = 'intercept' if task.failure_reason is not None else 'descend'
            goal = pregrasp if task.failure_reason is not None else low_goal
        elif task.descent_started and (
                self._pose_reached(task.robot_id, low_goal)
                or (getattr(task, 'descent_reached', False)
                    and self._pose_reached(task.robot_id, low_goal,
                                           position_tol=self.options['grasp_tolerance_m']+.006))):
            phase, goal = 'close', low_goal
        else:
            task.failure_reason = 'DESCENT_NOT_COMPLETED'
            phase, goal = 'descend', low_goal
        closed_width = float(self.options.get('closed_width_m', .045))
        position, rotation = errors(self.poses[task.robot_id], goal)
        q_goal = None
        q_guide_weight = 0.
        guide_w = float(self.options.get('joint_guide_weight', 6.))
        if guide_w > 0.:
            if phase == 'intercept' and position > .08 and descent_start-now > .30:
                q_goal = self._analytic_elbow_up_guide(
                    task.robot_id, pregrasp, branch_key=(task.task_id, 'intercept'))
                if q_goal is not None:
                    q_guide_weight = guide_w
            elif phase == 'transfer' and task.grasp_confirmed and (position > .08 or rotation > .35):
                state = self.placement_states.get(task.task_id)
                if state is not None and state.pre_place_goal is not None and not state.pre_place_reached:
                    # Always approach the close-in placement platform in clean front elbow-up posture
                    q_goal = self._analytic_elbow_up_guide(
                        task.robot_id, state.pre_place_goal,
                        branch_key=(task.task_id, 'transfer'), force_branch='front')
                    if q_goal is not None:
                        q_guide_weight = max(guide_w, 10.)
        return dict(goal=goal, phase=phase, position_error_m=position, rotation_error_rad=rotation,
                    task_id=task.task_id, object_id=task.object_id, revision=item['trajectory_revision'],
                    width_m=closed_width if phase in ('close', 'lift', 'transfer') else .09,
                    grasp_time_remaining_s=task.grasp_time-now,
                    pregrasp_time_remaining_s=descent_start-now,
                    latest_close_remaining_s=self._latest_close(task)-now, priority_role='task',
                    q_goal=q_goal, q_guide_weight=q_guide_weight)

    def _target(self, task, now):
        if getattr(self, 'requires_placement', False):
            return self._intercept_target(task, now)
        item = self.requests[task.task_id]
        observed = self.observed_objects.get(task.object_id)
        goal = np.array(item['selected_target']['tcp_transform'], dtype=float)
        if now >= task.grasp_time-1e-6 or task.approach_reached:
            goal = self._tracked_goal(item, observed)
        if task.grasp_confirmed:
            phase = 'lift'
            if task.task_id not in self.lift_goals:
                goal[2, 3] += self.options['lift_height']
                self.lift_goals[task.task_id] = goal.copy()
            goal = self.lift_goals[task.task_id]
        elif task.close_started_at is not None:
            phase = 'close'
        else:
            if not task.approach_reached:
                # Approach the predicted interception point before its time,
                # then follow the current object if that time has passed.
                pregrasp = goal.copy()
                pregrasp[2, 3] += self.options['approach_height']
                task.approach_reached = self._pose_reached(task.robot_id, pregrasp)
                if not task.approach_reached:
                    goal = pregrasp
            if not task.approach_reached:
                phase = 'approach'
            elif now >= task.grasp_time-1e-6 and self._pose_reached(task.robot_id, goal):
                phase = 'close'
            else:
                phase = 'descend'

        position, rotation = errors(self.poses[task.robot_id], goal)
        command = dict(goal=goal, phase=phase, position_error_m=position, rotation_error_rad=rotation,
                       task_id=task.task_id, object_id=task.object_id, revision=item['trajectory_revision'],
                       width_m=.045 if phase in ('close', 'lift') else .09)
        if self.options.get('descent_deadline') is not None:
            command['grasp_time_remaining_s'] = task.grasp_time - now
            command['latest_close_remaining_s'] = (
                task.finish_time - self.options['close_duration'] - self.observation_dt - now)
        return command

    def _hold(self, name, width=.09):
        q = self.states[name][0]
        self.states[name] = (q, np.zeros(6))
        self.applied_widths[name] = width
        if self.scene is not None:
            self.scene.arms[name].command(*self.states[name])
            self.scene.arms[name].set_width(width)

    def _actual_width(self, name):
        if self.scene is not None:
            return float(self.scene.arms[name].width())
        return float(self.applied_widths.get(name, .09))

    def _record_grasp_evidence(self, row):
        task_id, z = row['task_id'], row.get('object_z_m')
        if task_id not in self.grasp_baseline_z and row['phase'] in ('close', 'lift') and z is not None:
            self.grasp_baseline_z[task_id] = z
        if row['phase'] != 'lift' or z is None or task_id not in self.grasp_baseline_z:
            return
        rise = z-self.grasp_baseline_z[task_id]
        width = row.get('gripper_width_actual_m')
        # A 50 mm block between a 45 mm position target normally stops the
        # fingers near 50 mm. Reaching the 45 mm target means they closed in air.
        jaw_captured = width is not None and .046 <= width <= .056
        required_rise = min(.03, .4*self.options['lift_height'])
        row['object_lift_m'] = float(rise)
        row['grasp_jaw_captured'] = bool(jaw_captured)
        if jaw_captured and rise >= required_rise-1e-6:
            self.physical_lift_candidates.add(task_id)

    def _closest_z_symmetric(self, name, goal):
        candidates = []
        for angle in (0., .5*np.pi, np.pi, 1.5*np.pi):
            c, s = float(np.cos(angle)), float(np.sin(angle))
            rot_z = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            pose = goal.copy()
            pose[:3, :3] = goal[:3, :3] @ rot_z
            candidates.append(pose)
        return min(candidates, key=lambda pose: errors(self.poses[name], pose)[1])

    def _closest_jaw_symmetric(self, name, goal):
        """Parallel-jaw gripper is 180-deg Z-symmetric; pick the closer flip to halve wrist_3 travel."""
        if name not in getattr(self, 'poses', {}):
            return goal
        flipped = goal.copy()
        flipped[:3, :3] = goal[:3, :3] @ np.diag([-1., -1., 1.])
        return goal if errors(self.poses[name], goal)[1] <= errors(self.poses[name], flipped)[1] else flipped

    @staticmethod
    def _nearest_q0(az, q0, limit=4.0):
        """Choose az + 2*k*pi closest to q0 inside [-limit, limit] to avoid +/-pi wraparound reversals."""
        cands = [az + 2.*np.pi*k for k in (-1, 0, 1) if abs(az + 2.*np.pi*k) <= limit]
        if not cands:
            return float(np.clip(az, -limit, limit))
        return float(min(cands, key=lambda a: abs(a - q0)))

    def _analytic_elbow_up_guide(self, name, goal, branch_key=None, force_branch=None):
        """Zero-IK closed-form 5-joint (q0..q4) elbow-up + downward-wrist guide (UR5 only)."""
        if getattr(self, 'robot_model', 'ur5') != 'ur5':
            return None
        if not getattr(self, 'bases', None) or name not in self.bases or name not in getattr(self, 'states', {}):
            return None
        q_full = np.asarray(self.states[name][0], dtype=float)
        q_cur = q_full[:3]
        goal_local = (np.linalg.inv(self.bases[name]) @ np.r_[goal[:3, 3], 1.])[:3]
        L1, L2 = .425, .39225
        r_raw = float(np.hypot(goal_local[0], goal_local[1]))
        az_raw = float(np.arctan2(goal_local[1], goal_local[0]))
        az = self._nearest_q0(az_raw, q_cur[0])
        az_back = self._nearest_q0(float((az_raw + np.pi + np.pi) % (2.*np.pi) - np.pi), q_cur[0])
        r = float(np.clip(r_raw, .12, L1 + L2 - .03))
        dz = float((goal_local[2] + .172) - .089159)
        d = float(np.clip(np.hypot(r, dz), .12, L1 + L2 - .02))
        cos_b = float(np.clip((L1*L1 + L2*L2 - d*d) / (2.*L1*L2), -1., 1.))
        bend = float(np.pi - np.arccos(cos_b))
        cos_a = float(np.clip((L1*L1 + d*d - L2*L2) / (2.*L1*d), -1., 1.))
        phi_alpha = float(np.arctan2(dz, r) + np.arccos(cos_a))
        q_front = np.array([az, -phi_alpha, bend], dtype=float)
        q_back = np.array([az_back, -(np.pi - phi_alpha), -bend], dtype=float)
        q1_limits = self.options.get('shoulder_lift_limits')
        q1_lo, q1_hi = (float(q1_limits[0]), float(q1_limits[1])) if q1_limits is not None else (-np.inf, np.inf)
        if force_branch in ('front', 'back'):
            branch = force_branch
        else:
            cache = getattr(self, '_branch_cache', None)
            if cache is None:
                cache = {}
                self._branch_cache = cache
            branch = cache.get((name, branch_key)) if branch_key is not None else None
            if branch is None:
                back_in_bounds = (q1_lo <= q_back[1] <= q1_hi)
                if r_raw < .42 or not back_in_bounds:
                    branch = 'front'
                else:
                    w4_front = abs(float(q_full[4]) + .5*np.pi) if len(q_full) > 4 else 0.
                    w4_back = abs(float(q_full[4]) - .5*np.pi) if len(q_full) > 4 else 0.
                    cost_front = float(np.max(np.abs(q_front - q_cur))) + .35 * w4_front
                    cost_back = float(np.max(np.abs(q_back - q_cur))) + .35 * w4_back + .20
                    branch = 'front' if cost_front <= cost_back else 'back'
                if branch_key is not None:
                    cache[(name, branch_key)] = branch
        chosen3 = q_front.copy() if branch == 'front' else q_back.copy()
        chosen3[1] = float(np.clip(chosen3[1], q1_lo, q1_hi))
        if branch == 'front':
            q3 = float(-.5*np.pi - (chosen3[1] + chosen3[2]))
            q4 = float(-.5*np.pi)
        else:
            q3 = float((-1.5*np.pi - (chosen3[1] + chosen3[2]) + np.pi) % (2.*np.pi) - np.pi)
            q4 = float(.5*np.pi)
        return np.array([chosen3[0], chosen3[1], chosen3[2], q3, q4], dtype=float)

    def _transit_waypoint(self, name, goal, *, r_min=.44, r_max=.50, z_min=.50, avoid_base=True):
        """Route around shoulder dead-zone in the q0-unwinding direction and lift above conveyor when low."""
        if not getattr(self, 'bases', None) or name not in self.bases or name not in self.poses:
            return goal
        cur_world = self.poses[name][:3, 3]
        goal_world = goal[:3, 3]
        base = self.bases[name]
        inv_base = np.linalg.inv(base)
        cur_local = (inv_base @ np.r_[cur_world, 1.])[:3]
        goal_local = (inv_base @ np.r_[goal_world, 1.])[:3]
        p0, p1 = cur_local[:2], goal_local[:2]
        az0 = float(np.arctan2(p0[1], p0[0]))
        az1 = float(np.arctan2(p1[1], p1[0]))
        q0 = float(self.states[name][0][0]) if name in getattr(self, 'states', {}) else az0
        # Pick nearest equivalent q0 within [-4.0, 4.0] so rear-belt targets don't trigger a 300-deg reversal
        target_q0 = self._nearest_q0(az1, q0)
        delta_q0 = target_q0 - q0
        dxy = p1 - p0
        denom = float(np.dot(dxy, dxy))
        t_near = float(np.clip(-np.dot(p0, dxy) / max(denom, 1e-9), 0., 1.))
        seg_min_r = float(np.linalg.norm(p0 + t_near * dxy))
        if avoid_base and ((seg_min_r < .32 and abs(delta_q0) > 1.25) or abs(delta_q0) > 2.2):
            step_az = float(np.clip(delta_q0, -1.1, 1.1))
            az_mid = az0 + step_az
            r_mid = .46
            mid_local = np.array([float(np.cos(az_mid))*r_mid, float(np.sin(az_mid))*r_mid, z_min, 1.])
            waypoint = self._closest_z_symmetric(name, goal)
            waypoint[:3, 3] = (base @ mid_local)[:3]
            return waypoint
        if float(np.linalg.norm(goal_world[:2] - cur_world[:2])) < .40:
            return goal
        if cur_local[2] >= z_min - .08:
            return goal
        r_cur = float(np.clip(np.linalg.norm(p0), r_min, r_max))
        mid_local = np.array([float(np.cos(az0))*r_cur, float(np.sin(az0))*r_cur, z_min, 1.])
        waypoint = self._closest_z_symmetric(name, goal)
        waypoint[:3, 3] = (base @ mid_local)[:3]
        return waypoint

    def _escape_goal(self, name, goal):
        """High-clearance upright pose directly above current azimuth to recover from MPC_HOLD."""
        if not getattr(self, 'bases', None) or name not in self.bases or name not in self.poses:
            return goal
        base = self.bases[name]
        cur_local = (np.linalg.inv(base) @ np.r_[self.poses[name][:3, 3], 1.])[:3]
        az = float(np.arctan2(cur_local[1], cur_local[0]))
        esc_local = np.array([float(np.cos(az))*.48, float(np.sin(az))*.48, .52, 1.])
        pose = self._closest_z_symmetric(name, goal)
        pose[:3, 3] = (base @ esc_local)[:3]
        return pose

    def _nudge_escape(self, name, width, failures=None, streak=0):
        """Damped joint-space recovery pulling all 6 joints strictly inside bounds and upright."""
        q = np.array(self.states[name][0], dtype=float)
        if getattr(self, 'robot_model', 'ur5') != 'ur5':
            model = self.models[name]
            lo = np.asarray(model.limits.lower, dtype=float) + 0.05
            hi = np.asarray(model.limits.upper, dtype=float) - 0.05
            target = np.clip(np.asarray(model.q_ref, dtype=float), lo, hi)
            if not (failures and 'environment_collision' in failures and streak >= 25):
                target[0] = float(np.clip(q[0], lo[0], hi[0]))
        else:
            target = q.copy()
            # Always pull base (q0) and wrist_3 (q5) strictly inside [-3.0, 3.0] so joint_bounds cannot deadlock
            target[0] = float(np.clip(q[0], -3.0, 3.0))
            target[5] = float(np.clip(q[5], -3.0, 3.0))
            if failures and 'environment_collision' in failures and streak >= 25:
                target[0] = 0.
            q1_limits = self.options.get('shoulder_lift_limits')
            allow_neg_elbow = q1_limits is None or float(q1_limits[0]) < -2.15
            if allow_neg_elbow and q[2] < -.2:
                target[1:5] = np.array([-1.57, -1.55, -1.57, 1.57])
            else:
                target[1:5] = np.array([-1.57, 1.55, -1.57, -1.57])
        step = np.clip(target - q, -.045, .045)
        q_next = q + step
        dq_next = np.clip(step / max(self.observation_dt, 1e-3), -1.35, 1.35)
        self.states[name] = (q_next, dq_next)
        self.applied_widths[name] = width
        if self.scene is not None:
            self.scene.arms[name].command(q_next, dq_next)
            self.scene.arms[name].set_width(width)

    def _symmetric_home(self, name, model):
        """Pick the closest {0, 90, 180, 270}-deg Z-symmetric home pose to avoid unnecessary wrist unwind."""
        home = model.home
        candidates = []
        for angle in (0., .5*np.pi, np.pi, 1.5*np.pi):
            c, s = float(np.cos(angle)), float(np.sin(angle))
            rot_z = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            pose = home.copy()
            pose[:3, :3] = home[:3, :3] @ rot_z
            candidates.append(pose)
        return min(candidates, key=lambda pose: errors(self.poses[name], pose)[1])

    def _in_place_standby(self, name, z_min=.42):
        """Latch current pose for in-place standby/avoidance, lifting slightly only if too close to the belt."""
        cache = getattr(self, '_standby_poses', None)
        if cache is None:
            cache = {}
            self._standby_poses = cache
        if name in cache:
            return cache[name]
        if name not in getattr(self, 'poses', {}):
            return self.wait_goals[name]
        pose = self.poses[name].copy()
        if getattr(self, 'bases', None) and name in self.bases:
            base = self.bases[name]
            cur_local = (np.linalg.inv(base) @ np.r_[pose[:3, 3], 1.])[:3]
            changed = False
            if cur_local[2] < z_min - .06:
                cur_local[2] = z_min
                changed = True
            q_cur = self.states[name][0] if name in getattr(self, 'states', {}) else None
            r_xy = float(np.hypot(cur_local[0], cur_local[1]))
            if r_xy > .56 and ((self.robot_model == 'ur5' and q_cur is not None and q_cur[2] < .45) or r_xy > .65):
                scale = .54 / r_xy
                cur_local[0] *= scale
                cur_local[1] *= scale
                changed = True
            if changed:
                pose[:3, 3] = (base @ np.r_[cur_local, 1.])[:3]
        cache[name] = pose
        return pose

    def _avoid_goal(self, name, commands):
        """Hold current pose (at safe belt clearance) and let MPPI DynamicObsCost yield locally."""
        return self._in_place_standby(name, z_min=.42)

    def control(self, frame, active, result):
        commands = {}
        for task in active.values():
            if task.failure_reason is not None:
                continue
            if not task.grasp_checked and task.object_id not in frame.objects:
                task.failure_reason = 'OBJECT_OBSERVATION_LOST'
                task.status = 'FAILED_IN_REPLAY'
                task.grasp_checked = True
                result.events.append(dict(event=task.failure_reason, task_id=task.task_id, time=frame.time))
                continue
            command = self._target(task, frame.time)
            if task.failure_reason is None:
                commands[task.robot_id] = command
        idle_since = getattr(self, '_idle_since', None)
        if idle_since is None:
            idle_since = {}
            self._idle_since = idle_since
        standby_poses = getattr(self, '_standby_poses', None)
        if standby_poses is None:
            standby_poses = {}
            self._standby_poses = standby_poses
        for name in commands:
            idle_since.pop(name, None)
            standby_poses.pop(name, None)
        for name in getattr(self, 'models', {}):
            if name not in commands and name not in idle_since:
                idle_since[name] = frame.time
        if getattr(self, 'idle_wait_avoidance', getattr(self, 'static_wait_avoidance', False)) and commands:
            active_arms = list(commands)
            neighbors = getattr(self, 'conflict_neighbors', None)
            for name in self.wait_goals:
                if name in commands:
                    commands[name]['priority_role'] = 'task'
                    getattr(self, 'active_avoid_goals', {}).pop(name, None)
                    continue
                if neighbors is not None and not any(other in neighbors.get(name, ()) for other in active_arms):
                    getattr(self, 'active_avoid_goals', {}).pop(name, None)
                    continue
                goal = self._avoid_goal(name, commands)
                position, rotation = errors(self.poses[name], goal)
                commands[name] = dict(goal=goal, phase='avoid', position_error_m=position,
                                      rotation_error_rad=rotation, task_id='standby_'+name, object_id=None,
                                      revision=0, width_m=.09, priority_role='yield')
        if self.options.get('return_to_home', False):
            delay_s = float(self.options.get('return_home_delay_s', 0.))
            for name, model in self.models.items():
                if name in commands or name not in self.poses:
                    continue
                elapsed = frame.time - idle_since.get(name, frame.time)
                if elapsed < delay_s - 1e-6:
                    # Dwell in place at safe height before returning home so re-assignments avoid redundant base turns
                    standby = self._in_place_standby(name, z_min=.45)
                    s_pos, s_rot = errors(self.poses[name], standby)
                    if s_pos > .03:
                        commands[name] = dict(goal=standby, phase='standby', position_error_m=s_pos,
                                              rotation_error_rad=s_rot, task_id='dwell_'+name, object_id=None,
                                              revision=0, width_m=.09, priority_role='yield')
                    continue
                standby_poses.pop(name, None)
                home_goal = self._symmetric_home(name, model)
                home_pos_err, home_rot_err = errors(self.poses[name], home_goal)
                if home_pos_err <= .04 and home_rot_err <= .25:
                    continue
                goal = self._transit_waypoint(name, home_goal)
                position, rotation = errors(self.poses[name], goal)
                guide_w = float(self.options.get('joint_guide_weight', 6.))
                q_home = np.asarray(model.q_ref, dtype=float).copy()
                q_home[0] = float((q_home[0] + np.pi) % (2.*np.pi) - np.pi)
                commands[name] = dict(goal=goal, phase='return_home', position_error_m=max(position, .5),
                                      rotation_error_rad=rotation, task_id='home_'+name, object_id=None,
                                      revision=0, width_m=.09, priority_role='yield',
                                      q_goal=q_home if home_pos_err > .12 else None,
                                      q_guide_weight=guide_w if home_pos_err > .12 else 0.)
        keys = {name: (command['task_id'], command['revision'], command['phase'])
                for name, command in commands.items()}
        for name in list(self.moving):
            previous = self.command_keys.get(name)
            current = keys.get(name)
            changed = (self.options.get('planning_mode', 'sync') == 'async'
                       and previous is not None and current is not None and previous[:2] != current[:2])
            if name not in commands or changed:
                self._hold(name, .09)
                self.moving.discard(name)
        streaks = getattr(self, 'hold_streaks', None)
        if streaks:
            for name, command in commands.items():
                if streaks.get(name, 0) >= 6:
                    esc = self._escape_goal(name, command['goal'])
                    pos_e, rot_e = errors(self.poses[name], esc)
                    command['goal'] = esc
                    command['position_error_m'] = max(pos_e, .5) if command['phase'] == 'return_home' else pos_e
                    command['rotation_error_rad'] = rot_e
                    command['q_goal'] = None
                    command['q_guide_weight'] = 0.
        self.command_keys = keys
        outputs = self.fleet.step(frame, self.states, commands, self.stats)
        for name, command in commands.items():
            row = dict(time_s=frame.time, robot_id=name, task_id=command['task_id'],
                       revision=command['revision'], object_id=command['object_id'], phase=command['phase'],
                       target_world=command['goal'].tolist(), tcp_world_m=self.poses[name][:3, 3].tolist(),
                       position_error_m=command['position_error_m'], rotation_error_rad=command['rotation_error_rad'])
            row['priority_role'] = command.get('priority_role', 'task')
            if getattr(self, 'static_wait_avoidance', False):
                row['collision_priority_score'] = self.options.get('static_priority_collision_ratio', 3.) if row['priority_role']=='yield' else 1.
            observed = self.observed_objects.get(command['object_id'])
            if observed is not None:
                row.update(object_world_m=observed.position.tolist(), object_z_m=float(observed.position[2]))
            action = outputs[name]
            for key in ('grasp_time_remaining_s', 'pregrasp_time_remaining_s', 'latest_close_remaining_s'):
                if key in command:
                    row[key] = command[key]
            if 'descent_deadline' in action:
                row['descent_deadline'] = action['descent_deadline']
            if 'source_frame' in action:
                row.update(source_frame=action['source_frame'], source_time_s=action['source_time_s'],
                           action_age_s=frame.time-action['source_time_s'])
            if 'peer_plan_frames' in action:
                row['peer_plan_frames'] = action['peer_plan_frames']
            if action.get('pending'):
                row.update(status='PENDING', gripper_width_m=self.applied_widths.get(name, .09))
            elif 'constraint_failures' in action:
                streaks = getattr(self, 'hold_streaks', None)
                width = self.applied_widths.get(name, .09)
                if streaks is not None:
                    streaks[name] += 1
                if streaks is not None and streaks[name] >= 10:
                    self._nudge_escape(name, width, failures=action['constraint_failures'], streak=streaks[name])
                else:
                    self._hold(name, width)
                self.moving.discard(name)
                row.update(status='HOLD_INFEASIBLE', gripper_width_m=width,
                           constraint_failures=action['constraint_failures'],
                           mpc_wall_ms=action.get('mpc_wall_ms'))
                result.events.append(dict(event='MPC_HOLD', task_id=command['task_id'], time=frame.time,
                                          constraint_failures=action['constraint_failures']))
            else:
                if getattr(self, 'hold_streaks', None) is not None:
                    self.hold_streaks[name] = 0
                q, dq = action['q'], action['dq']
                if self.scene is None:
                    self.states[name] = (q, dq)
                else:
                    arm = self.scene.arms[name]
                    arm.command(q, dq)
                    arm.set_width(command['width_m'])
                self.moving.add(name)
                self.applied_widths[name] = command['width_m']
                task = active.get(command['task_id'])
                if task is not None and command['phase'] == 'release':
                    state = self.placement_states[task.task_id]
                    if state.release_started_at is None:
                        state.release_started_at = frame.time
                        result.events.append(dict(event='PLACEMENT_RELEASE_STARTED', task_id=task.task_id, time=frame.time))
                if task is not None and command['phase'] == 'close' and task.close_started_at is None:
                    task.close_started_at = frame.time
                    result.events.append(dict(event='GRIPPER_CLOSING_STARTED', task_id=task.task_id, time=frame.time))
                row.update(status='COMMAND', q_rad=q.tolist(), dq_rad_s=dq.tolist(),
                           ddq_rad_s2=action['ddq'].tolist(), gripper_width_m=command['width_m'],
                           best_acceleration=action['best_acceleration'],
                           planned_ee_path_length_m=action['planned_ee_path_length_m'],
                           mpc_wall_ms=action['mpc_wall_ms'])
            row['gripper_width_actual_m'] = self._actual_width(name)
            self._record_grasp_evidence(row)
            self.records.append(row)

    def close(self):
        self.fleet.close(self.stats)

    def write(self, directory):
        self.close()
        root = Path(directory)
        with (root/'joint_trajectories.jsonl').open('w', encoding='utf-8') as out:
            for row in self.records:
                out.write(json.dumps(row, allow_nan=False)+'\n')
        context = dict(n_arms=len(self.models), task_type='conveyor', alg='MR-STORM-'+self.options['planning_mode'].upper(),
                       variant_tag=self.options['neighbor_pruning']['mode'],
                       mppi_n_iters=self.options['iterations'], mppi_num_particles=self.options['particles'],
                       state_source='isaac' if self.scene is not None else 'command_replay')
        summary = summarize_run(self.stats, context)
        with (root/'experiment_summary.csv').open('w', newline='', encoding='utf-8-sig') as out:
            writer = csv.DictWriter(out, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        with (root/'rollout_timings.csv').open('w', newline='', encoding='utf-8-sig') as out:
            fields = dict.fromkeys(key for row in timing_rows(self.stats, context) for key in row)
            writer = csv.DictWriter(out, fieldnames=list(fields) or ['stage'])
            writer.writeheader()
            writer.writerows(timing_rows(self.stats, context))
        return dict(config=self.options, backend='curobo.ParallelMPPI', control_steps=len(self.records),
                    commands=sum(row['status']=='COMMAND' for row in self.records),
                    task_commands=sum(row['status']=='COMMAND' and row.get('priority_role')!='yield' for row in self.records),
                    yielding_commands=sum(row['status']=='COMMAND' and row.get('priority_role')=='yield' for row in self.records),
                    holds=sum(row['status']=='HOLD_INFEASIBLE' for row in self.records),
                    pending=sum(row['status']=='PENDING' for row in self.records),
                    async_solves=self.fleet.async_counts if self.options['planning_mode']=='async' else None,
                    physical_lift_candidates=len(self.physical_lift_candidates),
                    constraint_failures=dict(Counter(reason for row in self.records
                                                     for reason in row.get('constraint_failures', []))),
                    physical_execution=self.scene is not None and any(row['status']=='COMMAND' and row.get('priority_role')!='yield' for row in self.records))
