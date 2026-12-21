"""Native MR-STORM solver bridge. One original MpcSolver per conveyor arm."""
from copy import deepcopy
from pathlib import Path
from time import perf_counter, perf_counter_ns
from types import SimpleNamespace

import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import Cuboid, WorldConfig
from curobo.rollout.cost.custom.arm_base.dynamic_obs_cost import DynamicObsCost
from curobo.types.math import Pose
from curobo.types.state import JointState
from curobo.util_file import load_yaml
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.runtime_topics import get_topics, init_runtime_topics
from projects_root.experiments.utils.system_timing import SystemPlanningFrame
from .mpc_planner import MpcPlanner, publish_robot_context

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


class NativeFleet:
    def __init__(self, models, workspaces, belts, options, dt, object_count):
        self.names = list(models)
        self.bases = {name: np.array(workspaces[name]['base_pose'], float) for name in self.names}
        self.belts = belts
        self.profiling = options['profiling']
        self.planners = {}
        self.previous = {}
        self.reported_failures = {}
        count = len(models)
        init_runtime_topics(robots_per_env=count)
        topics = get_topics().get_default_env()
        robot_file = str(CONFIG/'ur5.yml')
        robot = load_yaml(robot_file)['robot_cfg']
        kin = robot['kinematics']
        self.joints = kin['cspace']['joint_names']
        self.spheres = sum(map(len, kin['collision_spheres'].values()))
        print(json.dumps(dict(event='MRSTORM_NATIVE_CONFIG', native_file=__file__,
                              planner_file=str(Path(__file__).with_name('mpc_planner.py')),
                              robot_config=robot_file,
                              shoulder_spheres=kin['collision_spheres']['shoulder_link'],
                              constraint_diagnostics=True)), flush=True)
        particle = load_yaml(str(CONFIG/'O.yml'))
        particle['model']['horizon'] = options['horizon']
        particle['model']['dt_traj_params']['max_dt'] = max(dt, particle['model']['dt_traj_params']['max_dt'])
        particle['mppi'].update(num_particles=options['particles'], n_iters=options['iterations'],
                                cold_start_n_iters=options['iterations'])
        dynamic = particle['cost']['custom']['arm_base']['dynamic_obs_cost']
        dynamic['neighbor_pruning'] = options['neighbor_pruning']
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
            predictor = planner.get_col_pred()
            if predictor is None or predictor.robot_id != i or planner.ordered_j_names != self.joints:
                raise RuntimeError(f'{name}: inconsistent dynamic obstacle context or UR5 joint order')
            self.planners[name] = planner
            self._check_calibration(name, models[name])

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

    @torch.no_grad()
    def step(self, frame, states, commands, stats):
        active = list(commands)
        board, errors, measured = [], [], []
        meta = dict(tphysics=frame.time, w_step=frame.frame)
        for name in self.names:
            planner = self.planners[name]
            q, dq = states[name]
            target = commands.get(name)
            task = target['task_id'] if target else None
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
            measured.append(torch.cat((world_positions, spheres[..., 3:]), dim=-1)[0])
            if not active:
                continue
            idle_ee = pos @ base[:3, :3].T + base[:3, 3]
            state = SimpleNamespace(positions=q, velocities=dq)
            board.append(planner.get_estimated_plan(self.joints, self.spheres, state,
                                                    naive=target is None))
            if target is None:
                # An idle arm publishes measured positions, never stale controls.
                world = board[-1]['task_space']
                for key, pts in [('ee', idle_ee), ('spheres', world_positions)]:
                    world[key]['p'] = pts.expand_as(world[key]['p'])
            errors.append((max(1.e-5, target['position_error_m']), target['rotation_error_rad'])
                          if target else (.01, 0.))
        # Use one shared observation snapshot for each arm's collision-frame count.
        balls = torch.stack(measured)
        distances = torch.cdist(balls[:, None, :, :3], balls[None, :, :, :3],
                                compute_mode='donot_use_mm_for_euclid_dist')
        contacts = (distances <= balls[:, None, :, None, 3] + balls[None, :, None, :, 3]).any((-1, -2))
        contacts.fill_diagonal_(False)
        for name, hit in zip(self.names, contacts.any(-1).tolist()):
            stats['agent_'+name]['arm_cols'].append((meta, int(hit)))
        if not active:
            return {}
        profile = self.profiling
        timing = None
        if profile.get('enabled', False) and profile.get('system_timing', True):
            timing = SystemPlanningFrame(frame.frame, active, device='cuda:0',
                                         cuda_events=profile.get('cuda_events', True))
        outputs = {}
        for i, name in enumerate(self.names):
            if name not in commands:
                continue
            planner = self.planners[name]
            target = commands[name]
            started = perf_counter()
            planner.solver.update_world(collision_world(self.bases[name], self.belts, frame,
                                                         target['object_id']))
            # The original first call sets only own radii. Populate neighbors on
            # that same control tick before the first scored rollout.
            if not planner.is_cpred_initialized:
                planner.update_col_pred(board, i, self.neighbors[i], errors)
            planner.update_col_pred(board, i, self.neighbors[i], errors)
            goal = Pose.from_list(pose_list(target['goal']), planner.solver.tensor_args)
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
                    q, dq = states[name]
                    floor_gaps = measured[i][:, 2] - measured[i][:, 3]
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
                outputs[name] = dict(constraint_failures=failures)
                continue
            length = planner.get_planned_ee_path_length()
            self.reported_failures.pop(name, None)
            if length is not None:
                agent['planned_ee_path_length_m'].append((meta, length))
            optimizer = planner.solver.solver.optimizers[0]
            outputs[name] = dict(q=values[0], dq=values[1], ddq=values[2],
                                 best_acceleration=optimizer.best_traj[0].detach().cpu().tolist(),
                                 planned_ee_path_length_m=length, mpc_wall_ms=(end_ns-begin_ns)/1.e6)
        if timing is not None:
            stats['system_stats']['planning_round_timing'].append((meta, timing.finish()))
        return outputs
