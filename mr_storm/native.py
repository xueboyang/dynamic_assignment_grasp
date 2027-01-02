"""Native MR-STORM solver bridge. One original MpcSolver per conveyor arm."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Lock
from pathlib import Path
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import Cuboid, WorldConfig
from curobo.rollout.cost.bound_cost import BoundCost
from curobo.rollout.cost.custom.arm_base.dynamic_obs_cost import DynamicObsCost
from curobo.rollout.cost.pose_cost import PoseCost
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.util_file import load_yaml
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.runtime_topics import get_topics, init_runtime_topics
from projects_root.experiments.utils.system_timing import SystemPlanningFrame
from .mpc_planner import MpcPlanner, publish_robot_context
from .deadline_cost import DescentTimeWeights

CONFIG = Path(__file__).resolve().parent / 'configs'


def pose_list(matrix):
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return [*matrix[:3, 3].tolist(), *quaternion[[3, 0, 1, 2]].tolist()]


def collision_world(base, belts, frame=None, target=None):
    # cuRobo worlds use the arm base frame. The shared plans board uses WORLD.
    inverse = np.linalg.inv(base)
    boxes = []
    for index, belt in enumerate(belts):
        pose = np.eye(4)
        pose[:3, 3] = belt['center']
        boxes.append(Cuboid(name=f'belt_{index}', pose=pose_list(inverse @ pose), dims=belt['size']))
    floor = np.eye(4)
    floor[2, 3] = -.05
    boxes.append(Cuboid(name='floor', pose=pose_list(inverse @ floor), dims=[30., 30., .1]))
    if frame is not None:
        for name, obj in frame.objects.items():
            if name == target:
                continue
            pose = np.eye(4)
            pose[:3, 3] = obj.pose.position
            pose[:3, :3] = obj.pose.rotation.as_matrix()
            boxes.append(Cuboid(name=name, pose=pose_list(inverse @ pose), dims=[.05]*3))
    return WorldConfig(cuboid=boxes)


class DeadlinePoseCost(PoseCost):
    """Apply the descent time weighting to the original CUDA pose cost."""

    def __init__(self, config, traj_dt, descent_duration, urgency_gain, deadline_gain):
        super().__init__(config)
        self.time_weights = DescentTimeWeights(self.tensor_args, traj_dt, descent_duration,
                                              urgency_gain, deadline_gain)
        self._pose_scale = 1.0

    def set_pose_scale(self, scale=1.0):
        self._pose_scale = float(scale)

    def set_remaining_time(self, remaining_s, clearance_m=0., clearance_weight=0.):
        return self.time_weights.set_remaining_time(remaining_s, clearance_m, clearance_weight)

    def forward(self, ee_pos_batch, ee_rot_batch, goal, link_name=None):
        cost = super().forward(ee_pos_batch, ee_rot_batch, goal, link_name)
        cost = self.time_weights.apply(cost, ee_pos_batch[..., 2], goal.goal_pose.position[..., 2].reshape(-1, 1))
        return cost * self._pose_scale if self._pose_scale != 1.0 else cost

    def forward_out_distance(self, ee_pos_batch, ee_rot_batch, goal, link_name=None):
        cost, rotation, position = super().forward_out_distance(
            ee_pos_batch, ee_rot_batch, goal, link_name)
        cost = self.time_weights.apply(cost, ee_pos_batch[..., 2], goal.goal_pose.position[..., 2].reshape(-1, 1))
        if self._pose_scale != 1.0:
            cost = cost * self._pose_scale
        return cost, rotation, position


class SingularityBoundCost(BoundCost):
    """Add robot-aware singularity safety and optional joint-space goal guidance to BoundCost."""

    def __init__(self, config, singularity_weight, q1_limits=None, robot_model='ur5'):
        super().__init__(config)
        self.robot_model = str(robot_model).lower()
        self.singularity_weight = float(singularity_weight)
        self.q1_limits = (float(q1_limits[0]), float(q1_limits[1])) if (q1_limits is not None and self.robot_model == 'ur5') else None
        self.q_goal = None
        self.q_guide_weight = 0.
        self._guide_vec = None

    def set_goal_guidance(self, q_goal, weight=0.):
        if q_goal is None or weight <= 0.:
            self.q_goal = None
            self.q_guide_weight = 0.
            return
        self.q_goal = np.asarray(q_goal, dtype=np.float32)
        self.q_guide_weight = float(weight)

    def forward(self, state_batch, retract_state=None, batch_retract_state_idx=None):
        cost = super().forward(state_batch, retract_state, batch_retract_state_idx)
        q = state_batch.position
        if self.robot_model == 'ur5':
            if q.shape[-1] >= 1 and self.singularity_weight > 0.:
                base_wind_pen = torch.relu(torch.abs(q[..., 0]) - 4.20).pow(2)
                cost = cost + (15. * self.singularity_weight) * base_wind_pen
            if q.shape[-1] >= 6 and self.singularity_weight > 0.:
                wrist3_wind_pen = torch.relu(torch.abs(q[..., 5]) - 4.5).pow(2)
                cost = cost + (15. * self.singularity_weight) * wrist3_wind_pen
            if q.shape[-1] >= 2 and self.q1_limits is not None:
                q1 = q[..., 1]
                q1_lo, q1_hi = self.q1_limits
                q1_viol = torch.relu(q1_lo - q1) + torch.relu(q1 - q1_hi)
                w_scale = max(self.singularity_weight, 10.)
                cost = cost + (2000. * w_scale) * q1_viol.pow(2) + (120. * w_scale) * q1_viol
                if q.shape[-1] >= 3 and q1_lo >= -2.15:
                    # Keep elbow bent above straight-arm singularity and in the positive front-elbow-up branch
                    q2_flip_pen = torch.relu(0.38 - q[..., 2]).pow(2)
                    cost = cost + (800. * w_scale) * q2_flip_pen
            if q.shape[-1] >= 3 and self.singularity_weight > 0.:
                q1, q2 = q[..., 1], q[..., 2]
                z_elbow_rel = -0.425 * torch.sin(q1)
                z_wrist_rel = z_elbow_rel - 0.39225 * torch.sin(q1 + q2)
                # 1) Keep elbow strictly above shoulder (valid for both base-rotated and overhead-flipped branches)
                elbow_low_pen = torch.relu(0.18 - z_elbow_rel).pow(2)
                # 2) Whenever the wrist is near conveyor/placement height (z_wrist_rel < 0.38 m),
                #    enforce relative elbow-up (z_elbow_rel >= z_wrist_rel + 0.05 m).
                #    During high overhead flip (z_wrist_rel > 0.55 m), low_wrist_mask -> 0 so flipping stays free.
                low_wrist_mask = torch.sigmoid(14.0 * (0.38 - z_wrist_rel))
                elbow_down_pen = low_wrist_mask * torch.relu(0.05 - (z_elbow_rel - z_wrist_rel)).pow(2)
                cost = cost + (300. * self.singularity_weight) * elbow_low_pen + (250. * self.singularity_weight) * elbow_down_pen
            if q.shape[-1] >= 5 and self.singularity_weight > 0.:
                # Avoid UR5 wrist singularity (q4 -> 0 or +/-pi, where wrist_1 & wrist_3 align and lock up)
                wrist_sing_pen = torch.relu(0.35 - torch.abs(torch.sin(q[..., 4]))).pow(2)
                cost = cost + (80. * self.singularity_weight) * wrist_sing_pen
        else:
            if q.shape[-1] >= 4 and self.singularity_weight > 0.:
                # Gently keep ER7 joint_4 centered near 0 without fighting tilted grasp orientations
                cost = cost + (2. * self.singularity_weight) * q[..., 3].pow(2)
            if q.shape[-1] >= 6 and self.singularity_weight > 0.:
                wrist3_wind_pen = torch.relu(torch.abs(q[..., 5]) - 3.4).pow(2)
                cost = cost + (20. * self.singularity_weight) * wrist3_wind_pen
            if q.shape[-1] >= 5 and self.singularity_weight > 0.:
                # Keep ER7 joint_5 strictly in the positive non-singular branch (> 0.22 rad)
                wrist_sing_pen = torch.relu(0.25 - q[..., 4]).pow(2)
                cost = cost + (50. * self.singularity_weight) * wrist_sing_pen
            dq = getattr(state_batch, 'velocity', None)
            if dq is not None and self.singularity_weight > 0.:
                # Mildly dampen q4/q6 wrist spin and keep velocity safely below 3.0-3.5 rad/s bounds
                wrist_spin = dq[..., 3].pow(2) + dq[..., 5].pow(2)
                vel_soft = torch.relu(torch.abs(dq) - 2.6).pow(2).sum(dim=-1)
                cost = cost + (2.5 * self.singularity_weight) * wrist_spin + (10. * self.singularity_weight) * vel_soft
        if self.q_goal is not None and self.q_guide_weight > 0.:
            target = torch.as_tensor(self.q_goal, device=q.device, dtype=q.dtype)
            if self._guide_vec is None or self._guide_vec.device != q.device or self._guide_vec.dtype != q.dtype:
                vec = [1.5, 1.5, 1.2, 1.0, 1.0, .5] if self.robot_model == 'ur5' else [1.6, 1.5, 1.4, 1.3, 1.2, 0.8]
                self._guide_vec = torch.tensor(vec, device=q.device, dtype=q.dtype)
            n = min(q.shape[-1], target.shape[-1], self._guide_vec.shape[-1])
            diff = q[..., :n] - target[:n]
            cost = cost + self.q_guide_weight * (diff.pow(2) * self._guide_vec[:n]).sum(dim=-1)
        return cost


class NativeFleet:
    def __init__(self, models, workspaces, belts, options, dt, object_count):
        self.names = list(models)
        self.bases = {name: np.array(workspaces[name]['base_pose'], float) for name in self.names}
        self.belts = belts
        self.profiling = options['profiling']
        self.planners = {}
        self.deadline_costs = {}
        self.bound_costs = {}
        self.previous = {}
        self.reported_failures = {}
        self.mode = options.get('planning_mode', 'sync')
        self.static_avoidance = bool(options.get('static_priority_order') and options.get('static_wait_avoidance', True))
        self.idle_avoidance = bool(options.get('idle_wait_avoidance', False))
        self.static_priority_ratio = options.get('static_priority_collision_ratio', 3.)
        self.avoid_pose_scale = float(options.get('avoid_pose_scale', 0.15))
        self.intercept_clearance_m = options.get('approach_height', 0.)
        self.intercept_clearance_weight = options.get('intercept_clearance_weight', 0.)
        self.priority_errors = None
        self.board_lock = Lock()
        self.board = [None] * len(self.names)
        self.errors = [None] * len(self.names)
        self.versions = [None] * len(self.names)
        self.futures = {}
        self.executor = None
        self.async_counts = dict(submitted=0, completed=0, discarded=0)
        count = len(models)
        init_runtime_topics(robots_per_env=count)
        topics = get_topics().get_default_env()
        self.robot_model = str(options.get('robot_model', 'ur5')).lower()
        robot_file = str(CONFIG / ('er7.yml' if self.robot_model == 'er7' else 'ur5.yml'))
        robot = load_yaml(robot_file)['robot_cfg']
        kin = robot['kinematics']
        self.joints = kin['cspace']['joint_names']
        self.spheres = sum(map(len, kin['collision_spheres'].values()))
        first_link = kin['collision_link_names'][0]
        print(json.dumps(dict(event='MRSTORM_NATIVE_CONFIG', native_file=__file__,
                              planner_file=str(Path(__file__).with_name('mpc_planner.py')),
                              robot_model=self.robot_model,
                              robot_config=robot_file,
                              shoulder_spheres=kin['collision_spheres'].get(first_link, []),
                              constraint_diagnostics=True)), flush=True)
        particle = load_yaml(str(CONFIG/'O.yml'))
        particle['model']['horizon'] = options['horizon']
        particle['model']['dt_traj_params']['max_dt'] = max(dt, particle['model']['dt_traj_params']['max_dt'])
        particle['mppi'].update(num_particles=options['particles'], n_iters=options['iterations'],
                                cold_start_n_iters=options['iterations'])
        dynamic = particle['cost']['custom']['arm_base']['dynamic_obs_cost']
        dynamic['neighbor_pruning'] = options['neighbor_pruning']
        if 'rotation_weight' in options:
            particle['cost']['pose_cfg']['weight'][0] = float(options['rotation_weight'])
        if 'position_weight' in options:
            particle['cost']['pose_cfg']['weight'][1] = float(options['position_weight'])
        if 'rotation_alpha' in options:
            particle['cost']['pose_cfg']['weight'][2] = float(options['rotation_alpha'])
        if 'position_alpha' in options:
            particle['cost']['pose_cfg']['weight'][3] = float(options['position_alpha'])
        if 'smooth_acc_weight' in options:
            particle['cost']['bound_cfg']['smooth_weight'][1] = float(options['smooth_acc_weight'])
        if 'smooth_jerk_weight' in options:
            particle['cost']['bound_cfg']['smooth_weight'][2] = float(options['smooth_jerk_weight'])
        if 'jerk_bound_weight' in options:
            particle['cost']['bound_cfg']['weight'][3] = float(options['jerk_bound_weight'])
        if 'stop_weight' in options:
            particle['cost']['stop_cfg']['weight'] = float(options['stop_weight'])
        if 'null_space_weight' in options:
            particle['cost']['bound_cfg']['null_space_weight'][0] = float(options['null_space_weight'])
        if self.robot_model == 'er7':
            # ER7 spherical-wrist MPPI tuning (UR5 particle parameters remain untouched)
            particle['mppi']['init_cov'] = float(options.get('er7_init_cov', 0.35))
            particle['cost']['bound_cfg']['smooth_weight'][1] = max(float(particle['cost']['bound_cfg']['smooth_weight'][1]), 7.0)
            particle['cost']['bound_cfg']['null_space_weight'][0] = max(float(particle['cost']['bound_cfg']['null_space_weight'][0]), 0.8)
        if 'primitive_collision_activation_distance' in options:
            particle['cost']['primitive_collision_cfg']['activation_distance'] = float(
                options['primitive_collision_activation_distance'])
        if 'wta_trust' in options:
            dynamic['wta_trust'] = float(options['wta_trust'])
        if self.static_avoidance:
            dynamic['wta_trust'] = 1.0
        if 'safety_margin' in options:
            dynamic['safety_margin'] = float(options['safety_margin'])
        self.effective_cost_options = dict(pose_weight=list(particle['cost']['pose_cfg']['weight']),
                                           smooth_acc_weight=particle['cost']['bound_cfg']['smooth_weight'][1],
                                           smooth_jerk_weight=particle['cost']['bound_cfg']['smooth_weight'][2],
                                           jerk_bound_weight=particle['cost']['bound_cfg']['weight'][3],
                                           stop_weight=particle['cost']['stop_cfg']['weight'],
                                           null_space_weight=particle['cost']['bound_cfg']['null_space_weight'][0],
                                           primitive_collision_activation_distance=particle['cost']['primitive_collision_cfg']['activation_distance'],
                                           wta_trust=dynamic['wta_trust'],
                                           safety_margin=dynamic['safety_margin'],
                                           prior_rule=dynamic['prior_rule'],
                                           neighbor_pruning=dynamic['neighbor_pruning'],
                                           robot_model=self.robot_model,
                                           static_wait_avoidance=self.static_avoidance,
                                           static_priority_collision_ratio=self.static_priority_ratio if self.static_avoidance else None,
                                           shoulder_lift_limits=options.get('shoulder_lift_limits') if self.robot_model == 'ur5' else None)
        print(json.dumps(dict(event='MRSTORM_COST_CONFIG', **self.effective_cost_options)), flush=True)
        self.neighbors = [[j for j in range(count) if j != i] for i in range(count)]
        for i, name in enumerate(self.names):
            publish_robot_context(i, topics[i], pose_list(self.bases[name]), (count-1)*self.spheres,
                                  self.spheres, particle, self.neighbors[i], [particle]*count,
                                  [robot_file]*count, [(self.spheres, 0)]*count)
        for i, name in enumerate(self.names):
            # DynamicObsCost uses a class-level construction counter. Reset explicitly
            # at each solver boundary, including successive Isaac scene presets.
            DynamicObsCost._assignment_index = i
            args = dict(override_particle_file=deepcopy(particle), step_dt=dt,
                        use_cuda_graph=False, use_cuda_graph_metrics=False,
                        self_collision_check=True, collision_checker_type=CollisionCheckerType.PRIMITIVE,
                        collision_cache={'obb': len(belts)+1+object_count}, use_mppi=True,
                        use_lbfgs=False, plot_costs=False)
            planner = MpcPlanner(pose_list(self.bases[name]), args, deepcopy(robot),
                                 collision_world(self.bases[name], belts), particle,
                                 profiling_cfg=self.profiling, record_planned_ee_path_length=True)
            rollout = planner.solver.solver.optimizers[0].rollout_fn
            deadline = options.get('descent_deadline')
            if deadline is not None:
                # Only the sampled MPPI objective is changed. The safety and
                # convergence rollouts retain their original pose cost.
                cost = DeadlinePoseCost(deepcopy(rollout.cost_cfg.pose_cfg),
                                        rollout.dynamics_model.traj_dt.detach().cpu().numpy(),
                                        options['descent_duration'], **deadline)
                if not rollout.goal_cost.enabled:
                    cost.disable_cost()
                rollout.goal_cost = cost
                self.deadline_costs[name] = cost
            singularity_weight = float(options.get('singularity_weight', 0.))
            joint_guide_weight = float(options.get('joint_guide_weight', 6.))
            q1_limits = options.get('shoulder_lift_limits') if self.robot_model == 'ur5' else None
            if (singularity_weight > 0. or joint_guide_weight > 0. or q1_limits is not None) and hasattr(rollout, 'bound_cost') and rollout.bound_cost.enabled:
                bound_cost = SingularityBoundCost(deepcopy(rollout.cost_cfg.bound_cfg), singularity_weight,
                                                  q1_limits=q1_limits, robot_model=self.robot_model)
                rollout.bound_cost = bound_cost
                self.bound_costs[name] = bound_cost
            predictor = planner.get_col_pred()
            if predictor is None or predictor.robot_id != i or planner.ordered_j_names != self.joints:
                raise RuntimeError(f'{name}: inconsistent dynamic obstacle context or {self.robot_model.upper()} joint order')
            self.planners[name] = planner
            self._check_calibration(name, models[name])
        if self.mode == 'async':
            # A separate FK model belongs exclusively to the simulation thread.
            self.observation_model = CudaRobotModel(CudaRobotModelConfig.from_data_dict(deepcopy(robot)))
            self.executor = ThreadPoolExecutor(max_workers=count, thread_name_prefix='mrstorm')

    @torch.no_grad()
    def target_spheres(self, name, joint_positions):
        """World collision spheres at candidate target configurations."""
        planner = self.planners[name]
        model = self.observation_model if self.mode == 'async' else planner.crm
        tensor = planner.solver.tensor_args.to_device
        balls = model.forward(tensor(np.asarray(joint_positions)))[-1]
        base = tensor(self.bases[name])
        xyz = balls[..., :3] @ base[:3, :3].T + base[:3, 3]
        return torch.cat((xyz, balls[..., 3:]), -1).cpu().numpy().copy()

    def _check_calibration(self, name, model):
        planner = self.planners[name]
        q = np.stack([model.q_ref, model.q_ref + np.array([.1, -.1, .08, .12, .03, -.15])])
        pos, quat, *_ = planner.crm.forward(planner.solver.tensor_args.to_device(q))
        rotation = Rotation.from_quat(quat.detach().cpu().numpy()[:, [1, 2, 3, 0]])
        local = np.tile(np.eye(4), (2, 1, 1))
        local[:, :3, :3] = rotation.as_matrix()
        local[:, :3, 3] = pos.detach().cpu().numpy()
        if not np.allclose(self.bases[name] @ local, model.fk_batch(q), atol=.005, rtol=0):
            raise ValueError(f'{name}: cuRobo TCP does not match calibrated UR5 geometry')

    def _prepare(self, i, name, state, target, frame, publish=True):
        planner = self.planners[name]
        q, dq = state
        task = (target['task_id'], target['revision']) if target else None
        if task != self.previous.get(name):
            planner.solver.reset()
            planner.cmd_state_full = None
        self.previous[name] = task
        tensor = planner.solver.tensor_args.to_device
        current = JointState.from_position(tensor(q).view(1, -1), joint_names=self.joints)
        current.velocity.copy_(tensor(dq).view(1, -1))
        planner.update_state(current)
        pos, _, _, _, _, _, spheres = planner.crm.forward(current.position)
        base = tensor(self.bases[name])
        world_positions = spheres[..., :3] @ base[:3, :3].T + base[:3, 3]
        measured = torch.cat((world_positions, spheres[..., 3:]), dim=-1)[0].clone()
        if not publish:
            return measured
        idle_ee = pos @ base[:3, :3].T + base[:3, 3]
        plan = planner.get_estimated_plan(self.joints, self.spheres,
                                          SimpleNamespace(positions=q, velocities=dq),
                                          naive=target is None)
        if target is None:
            world = plan['task_space']
            for key, pts in [('ee', idle_ee), ('spheres', world_positions)]:
                world[key]['p'] = pts.expand_as(world[key]['p'])
        # Published tensors must not alias mutable solver/FK buffers.
        def snapshot(value):
            if isinstance(value, dict):
                return {key: snapshot(item) for key, item in value.items()}
            return value.detach().clone() if isinstance(value, torch.Tensor) else value
        plan = snapshot(plan)
        if self.mode == 'async':
            torch.cuda.current_stream(device=planner.solver.tensor_args.device).synchronize()
        error = (max(1.e-5, target['position_error_m']), target['rotation_error_rad']) if target else (.01, 0.)
        with self.board_lock:
            self.board[i] = plan
            self.errors[i] = error
            self.versions[i] = frame.frame
        return measured

    def _boards(self):
        with self.board_lock:
            return list(self.board), list(self.errors), list(self.versions)

    def _record_contacts(self, frame, measured, stats):
        meta = dict(tphysics=frame.time, w_step=frame.frame)
        balls = torch.stack(measured)
        distances = torch.cdist(balls[:, None, :, :3], balls[None, :, :, :3],
                                compute_mode='donot_use_mm_for_euclid_dist')
        contacts = (distances <= balls[:, None, :, None, 3] + balls[None, :, None, :, 3]).any((-1, -2))
        contacts.fill_diagonal_(False)
        for name, hit in zip(self.names, contacts.any(-1).tolist()):
            stats['agent_'+name]['arm_cols'].append((meta, int(hit)))

    def _solve(self, i, name, frame, state, target, measured, stats, timing=None):
        meta = dict(tphysics=frame.time, w_step=frame.frame)
        board, errors, versions = self._boards()
        if self.priority_errors is not None:
            errors = self.priority_errors
        planner = self.planners[name]
        started = perf_counter()
        planner.solver.update_world(collision_world(self.bases[name], self.belts, frame,
                                                     target['object_id']))
        # The original first call sets only own radii. Populate neighbors on
        # that same control tick before the first scored rollout.
        if not planner.is_cpred_initialized:
            planner.update_col_pred(board, i, self.neighbors[i], errors)
        planner.update_col_pred(board, i, self.neighbors[i], errors)
        goal = Pose.from_list(pose_list(target['goal']), planner.solver.tensor_args)
        deadline_metadata = {}
        if name in self.deadline_costs:
            self.deadline_costs[name].set_pose_scale(self.avoid_pose_scale if target['phase'] == 'avoid' else 1.0)
            if target['phase'] == 'intercept':
                remaining = (target.get('pregrasp_time_remaining_s', target.get('grasp_time_remaining_s'))
                             if self.intercept_clearance_weight > 0. else None)
            elif target['phase'] == 'descend':
                remaining = (target['latest_close_remaining_s']
                             if 'pregrasp_time_remaining_s' in target
                             else target['grasp_time_remaining_s'])
            else:
                remaining = None
            details = self.deadline_costs[name].set_remaining_time(
                remaining, self.intercept_clearance_m if target['phase']=='intercept' else 0.,
                self.intercept_clearance_weight)
            if details is not None:
                deadline_metadata['descent_deadline'] = dict(
                    grasp_time_remaining_s=target['grasp_time_remaining_s'],
                    phase_time_remaining_s=remaining, **details)
        if name in self.bound_costs:
            self.bound_costs[name].set_goal_guidance(target.get('q_goal'), float(target.get('q_guide_weight', 0.)))
        input_ms = (perf_counter()-started)*1000
        begin_ns = perf_counter_ns()
        action = planner.yield_action({planner.ee_link_name: goal})
        end_ns = perf_counter_ns()
        if timing is not None:
            timing.add_call(name, begin_ns, end_ns, planner.solver.rollout_profiler)
        agent = stats['agent_'+name]
        if planner.last_rollout_profile is not None:
            planner.last_rollout_profile['input_host_ms'] = input_ms
            agent['rollout_timing'].append((meta, planner.last_rollout_profile))
        js = action.get_ordered_joint_state(self.joints)
        values = [x.detach().cpu().numpy().reshape(-1).copy()
                  for x in (js.position, js.velocity, js.acceleration)]
        if not planner.last_feasible or not np.isfinite(values).all():
            failures = list(planner.last_constraint_failures)
            if not np.isfinite(values).all():
                failures.append('nonfinite_command')
            # Report once per robot and failure combination, even when profiling is off.
            if self.reported_failures.get(name) != failures:
                q, dq = state
                floor_gaps = measured[:, 2] - measured[:, 3]
                diagnostic = dict(event='MRSTORM_INFEASIBLE', robot_id=name,
                                  time_s=frame.time, constraint_failures=failures,
                                  current_q_rad=q.tolist(), current_dq_rad_s=dq.tolist(),
                                  min_floor_clearance_m=float(floor_gaps.min().item())
                                  if torch.isfinite(floor_gaps).all().item() else None,
                                  proposed_q_rad=values[0].tolist() if np.isfinite(values[0]).all() else None,
                                  proposed_dq_rad_s=values[1].tolist() if np.isfinite(values[1]).all() else None,
                                  target_world=target['goal'].tolist())
                print(json.dumps(diagnostic, allow_nan=False), flush=True)
                self.reported_failures[name] = failures
            planner.solver.reset()
            planner.cmd_state_full = None
            return dict(constraint_failures=failures, peer_plan_frames=versions,
                        mpc_wall_ms=(end_ns-begin_ns)/1.e6, **deadline_metadata)
        length = planner.get_planned_ee_path_length()
        self.reported_failures.pop(name, None)
        if length is not None:
            agent['planned_ee_path_length_m'].append((meta, length))
        optimizer = planner.solver.solver.optimizers[0]
        return dict(peer_plan_frames=versions, q=values[0], dq=values[1], ddq=values[2],
                             best_acceleration=optimizer.best_traj[0].detach().cpu().tolist(),
                             planned_ee_path_length_m=length, mpc_wall_ms=(end_ns-begin_ns)/1.e6,
                             **deadline_metadata)

    @staticmethod
    def _command_key(target):
        if target is None:
            return None
        return (target['task_id'], target['revision'], target['phase'])

    @torch.no_grad()
    def _async_agent(self, i, name, frame, state, target):
        stats = {'agent_'+name: defaultdict(list)}
        measured = self._prepare(i, name, state, target, frame)
        if target is None:
            return None, stats
        result = self._solve(i, name, frame, state, target, measured, stats)
        recorder = getattr(self.planners[name].solver, 'rollout_profiler', None)
        if recorder is not None:
            recorder.last_cuda_events = None
        result['source_frame'] = frame.frame
        result['source_time_s'] = frame.time
        return result, stats

    def _collect(self, future, stats):
        result, local = future.result()
        for agent, metrics in local.items():
            for metric, entries in metrics.items():
                stats[agent][metric].extend(entries)
        return result

    def _async_step(self, frame, states, commands, stats):
        # Measure physical contacts on the main thread, independently of worker FK.
        measured = []
        tensor = self.planners[self.names[0]].solver.tensor_args.to_device
        for name in self.names:
            spheres = self.observation_model.forward(tensor(states[name][0]).view(1, -1))[-1]
            base = tensor(self.bases[name])
            xyz = spheres[..., :3] @ base[:3, :3].T + base[:3, 3]
            measured.append(torch.cat((xyz, spheres[..., 3:]), -1)[0].clone())
        self._record_contacts(frame, measured, stats)
        if commands and (any(version is None for version in self.versions)
                         or (not self.futures and all(v is None for v in self.previous.values()))):
            # Seed every peer before any background optimizer starts.
            for i, name in enumerate(self.names):
                self._prepare(i, name, states[name], None, frame)
        return self._dispatch_async(frame, states, commands, stats)

    def _dispatch_async(self, frame, states, commands, stats):
        outputs = {}
        for i, name in enumerate(self.names):
            target = commands.get(name)
            key = self._command_key(target)
            pending = self.futures.get(name)
            if pending is not None and pending[0].done():
                future, old_key = self.futures.pop(name)
                result = self._collect(future, stats)
                if result is not None:
                    self.async_counts['completed'] += 1
                    if key == old_key:
                        outputs[name] = result
                    else:
                        self.async_counts['discarded'] += 1
            if name not in self.futures and (target is not None or commands or (pending is not None and pending[1] is not None)):
                state = tuple(np.array(value, copy=True) for value in states[name])
                future = self.executor.submit(self._async_agent, i, name, deepcopy(frame), state, deepcopy(target))
                self.futures[name] = (future, key)
                if target is not None:
                    self.async_counts['submitted'] += 1
            if target is not None:
                outputs.setdefault(name, dict(pending=True))
        return outputs

    def close(self, stats):
        if self.executor is None:
            return
        self.executor.shutdown(wait=True)
        self.executor = None
        for future, _ in self.futures.values():
            result = self._collect(future, stats)
            if result is not None:
                self.async_counts['completed'] += 1
                self.async_counts['discarded'] += 1
        self.futures.clear()

    @torch.no_grad()
    def step(self, frame, states, commands, stats):
        if self.mode == 'async':
            return self._async_step(frame, states, commands, stats)
        # Seed each neighbor before the first solve, then follow the upstream
        # sequential publish / sense / solve order on subsequent rounds.
        if not commands:
            measured = [self._prepare(i, name, states[name], None, frame, publish=False)
                        for i, name in enumerate(self.names)]
            self.board = [None] * len(self.names)
            self._record_contacts(frame, measured, stats)
            return {}
        if self.static_avoidance:
            self.priority_errors = [(self.static_priority_ratio if commands.get(name, {}).get('priority_role') == 'yield' else 1., 0.) for name in self.names]
        initial = any(plan is None for plan in self.board)
        measured = {}
        for i, name in enumerate(self.names):
            if initial or name not in commands:
                measured[name] = self._prepare(i, name, states[name], commands.get(name), frame)
        active = list(commands)
        timing = None
        if active and self.profiling.get('enabled', False) and self.profiling.get('system_timing', True):
            timing = SystemPlanningFrame(frame.frame, active, device='cuda:0',
                                         cuda_events=self.profiling.get('cuda_events', True))
        outputs = {}
        order = list(enumerate(self.names))
        if self.static_avoidance or self.idle_avoidance:
            order.sort(key=lambda pair: commands.get(pair[1], {}).get('priority_role') == 'yield')
        for i, name in order:
            if name not in commands:
                continue
            if name not in measured:
                measured[name] = self._prepare(i, name, states[name], commands[name], frame)
            outputs[name] = self._solve(i, name, frame, states[name], commands[name], measured[name], stats, timing)
            outputs[name].update(source_frame=frame.frame, source_time_s=frame.time)
            if self.static_avoidance or self.idle_avoidance:
                # Publish the freshly optimized high-priority trajectory before
                # a yielding arm evaluates its own rollout.
                self._prepare(i, name, states[name], commands[name], frame)
        self._record_contacts(frame, [measured[name] for name in self.names], stats)
        if timing is not None:
            stats['system_stats']['planning_round_timing'].append(
                (dict(tphysics=frame.time, w_step=frame.frame), timing.finish()))
        return outputs
