"""Source methods extracted from MR-STORM benchmark_sim.py, independent of Kit."""
from __future__ import annotations

from copy import copy
from time import perf_counter
from threading import Lock
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
from curobo.geom.types import WorldConfig
from curobo.opt.particle.parallel_mppi import ParallelMPPI
from curobo.rollout.cost.custom.arm_base.dynamic_obs_cost import DynamicObsCost
from curobo.rollout.rollout_base import Goal
from curobo.rollout.arm_reacher import ArmReacher
from curobo.types.math import Pose
from curobo.types.state import JointState, FilterCoeff
from curobo.types.tensor import T_DOF
from curobo.util.rollout_timing import RolloutProfiler, profiling_solver_options
from curobo.util_file import load_yaml
from curobo.wrap.reacher.mpc import MpcSolver, MpcSolverConfig
from curobo.wrap.wrap_mpc import WrapMpc
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.dynamic_obs_coll_checker import DynamicObsCollPredictor
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.frame_utils import FrameUtils
from projects_root.projects.dynamic_obs.dynamic_obs_predictor.neighbor_pruning import translational_manipulability
from projects_root.utils.transforms import transform_poses_batched_optimized_for_spheres

def publish_robot_context(robot_idx:int, robot_context:dict,robot_pose:list, n_obstacle_spheres:int, robot_sphere_count:int, mpc_cfg:dict, col_pred_with_robot:List[int], mpc_config_paths:List[str], robot_config_paths:List[str], robot_sphere_counts_split:List[Tuple[int, int]]):
    """
    Publish robot context ("topics") to the environment topics.
    TODO: Re-design this whole approach, give better names to the variables ()
    """

    # Populate robot context directly in env_topics[i]
    robot_context["env_id"] = 0
    robot_context["robot_id"] = robot_idx
    robot_context["robot_pose"] = robot_pose
    robot_context["n_obstacle_spheres"] = n_obstacle_spheres

    robot_context["n_own_spheres"] = robot_sphere_count
    robot_context["horizon"] = mpc_cfg["model"]["horizon"]
    robot_context["n_rollouts"] = mpc_cfg["mppi"]["num_particles"]
    robot_context["col_pred_with"] = col_pred_with_robot

    # Add new fields for sparse sphere functionality
    robot_context["mpc_config_paths"] = mpc_config_paths
    robot_context["robot_config_paths"] = robot_config_paths
    robot_context["robot_sphere_counts"] = robot_sphere_counts_split  # [(base, extra), ...]
    robot_context["link_name_to_pose"] = {}
    robot_context["name_link_to_target"] = {}
    robot_context["target_name_to_pose"] = {}

class CuPlanner:
    def __init__(self,
        base_pose:list[float],
            solver:MpcSolver,
            solver_config:MpcSolverConfig,
        ordered_j_names:list[str],
        robot_cfg:dict
        ):

        self.base_pose = base_pose # robot base pose in world frame
        self.solver = solver
        self.solver_config = solver_config
        self.ordered_j_names = ordered_j_names
        self.is_cpred_initialized = False
        # setup all "goal-constrained" links (links that we can set goals for): ee (musts) + (optional) extra links:
        self.ee_link_name:str = self.solver.kinematics.ee_link # end effector link name, based on the robot config
        self.constrained_links_names:list[str] = copy(self.solver.kinematics.link_names) # all links that we can set goals for (except ee link), based on the robot config
        if self.ee_link_name in self.constrained_links_names: # ee link should not be in extra links, so we remove it
            self.constrained_links_names.remove(self.ee_link_name)

        # buffer for the state of the current planning goals (for ee link + extra constrained links)
        self.plan_goals:dict[str, Pose] = {}

        self.crm = CudaRobotModel(CudaRobotModelConfig.from_data_dict(robot_cfg))

    def goals_dict_W_to_R(self, robot_pose:list[float], goals_W:dict[str, Pose])->dict[str, Pose]:
        """
        convert the goals to the robot's base frame
        """
        F = robot_pose
        goals_R = {}
        for link_name, goal in goals_W.items():
            p_goal_R, q_goal_R = FrameUtils.world_to_F(np.array(F[:3]), np.array(F[3:]), goal.position.flatten().cpu().numpy(), goal.quaternion.flatten().cpu().numpy())
            goals_R[link_name] = Pose(position=self.solver.tensor_args.to_device(torch.from_numpy(p_goal_R)), quaternion=self.solver.tensor_args.to_device(torch.from_numpy(q_goal_R)))
        return goals_R

    def goals_dict_R_to_W(self, robot_pose:list[float], goals_R:dict[str, Pose])->dict[str, Pose]:
        """
        convert the goals to the world frame
        """
        F = robot_pose
        goals_W = {}
        for link_name, goal in goals_R.items():
            p_goal_W, q_goal_W = FrameUtils.F_to_world(np.array(F[:3]), np.array(F[3:]), np.array(goal.position.flatten().cpu().numpy()), np.array(goal.quaternion.flatten().cpu().numpy()))
            goals_W[link_name] = Pose(position=self.solver.tensor_args.to_device(torch.from_numpy(p_goal_W)), quaternion=self.solver.tensor_args.to_device(torch.from_numpy(q_goal_W)))
        return goals_W

class MpcPlanner(CuPlanner):
    def __init__(self, base_pose:list[float], solver_config_dict: dict, robot_cfg:dict, world_cfg:WorldConfig,
                 particle_file_path:Union[str,dict], profiling_cfg=None, record_planned_ee_path_length=False):

        self.solver:MpcSolver # declaring for linter
        profiling_cfg = profiling_cfg or {}
        solver_config_dict = profiling_solver_options(solver_config_dict, profiling_cfg)
        _solver_cfg = MpcSolverConfig.load_from_robot_config(
            robot_cfg,
            world_cfg,
            **solver_config_dict
        )
        solver = MpcSolver(_solver_cfg)
        ordered_j_names = solver.rollout_fn.joint_names
        self.cmd_state_full = None
        super().__init__(base_pose, solver, _solver_cfg, ordered_j_names, robot_cfg)
        if record_planned_ee_path_length and isinstance(solver.solver.optimizers[-1], ParallelMPPI):
            solver.solver.optimizers[-1].record_best_ee_rollout = True

        retract_cfg = self.solver.rollout_fn.dynamics_model.retract_config.clone().unsqueeze(0)
        joint_names = self.solver.rollout_fn.joint_names
        state = self.solver.rollout_fn.compute_kinematics(
            JointState.from_position(retract_cfg, joint_names=joint_names)
        )
        self.current_state = JointState.from_position(retract_cfg, joint_names=joint_names)


        # _initial_ee_target_pose = Pose(state.ee_pos_seq, quaternion=state.ee_quat_seq)
        # _initial_constrained_links_target_poses = {name: state.link_poses[name] for name in self.constrained_links_names}

        initial_goals_R = {self.ee_link_name: Pose(position=state.ee_pos_seq, quaternion=state.ee_quat_seq)}
        for link_name in self.constrained_links_names:
            initial_goals_R[link_name] = state.link_poses[link_name]

        initial_goals_W = self.goals_dict_R_to_W(self.base_pose, initial_goals_R)
        self.plan_goals = initial_goals_W

        goal_R = Goal(
            current_state=self.current_state,
            goal_state=JointState.from_position(retract_cfg, joint_names=joint_names),
            goal_pose=initial_goals_R[self.ee_link_name],
            links_goal_pose={link_name:initial_goals_R[link_name] for link_name in self.constrained_links_names}
        )



        self.solver_goal_buf_R = self.solver.setup_solve_single(goal_R, 1)
        self.solver.update_goal(self.solver_goal_buf_R)
        # The first scored solve runs only after all arms have published their spheres.
        # Warmup coverage is controlled by the original rollout profiler.
        self.last_rollout_profile = None
        if profiling_cfg.get('enabled', False):
            self.solver.rollout_profiler = RolloutProfiler(
                device=self.solver.tensor_args.device,
                warmup_steps=profiling_cfg.get('warmup_steps', 10),
                sample_every=profiling_cfg.get('sample_every', 1),
                cuda_events=profiling_cfg.get('cuda_events', True),
                retain_cuda_events=profiling_cfg.get('system_timing', True))

        # self.crm = CudaRobotModel(CudaRobotModelConfig.from_data_dict(robot_cfg))
        self.particle_cfg_dict = load_yaml(particle_file_path)
        self.particle_file_path = particle_file_path
        self.solver_cfg_dict = solver_config_dict
        self.dyn_obs_cost_in_cfg = "cost" in self.particle_cfg_dict and "custom" in self.particle_cfg_dict["cost"] and "arm_base" in self.particle_cfg_dict["cost"]["custom"] and "dynamic_obs_cost" in self.particle_cfg_dict["cost"]["custom"]["arm_base"]
        self.graph_kinematics = None
        if self.dyn_obs_cost_in_cfg:
            pruning = self.particle_cfg_dict['cost']['custom']['arm_base']['dynamic_obs_cost'].get('neighbor_pruning', {})
            if pruning.get('mode') == 'gnn':
                self.graph_kinematics = CudaRobotModel(CudaRobotModelConfig.from_data_dict(robot_cfg))

    def yield_action(self, goals:dict[str, Pose]):

        # if self._outdated_plan_goals(goals):
        # save the new goals for tracking in future if goals changed
        input_update_started = perf_counter()
        self.plan_goals = goals

        # update the solver goal buffer with the new goals (in robot frame)
        goals_R = self.goals_dict_W_to_R(self.base_pose, goals)
        self.solver_goal_buf_R.goal_pose.copy_(goals_R[self.ee_link_name]) # ee link goal
        for link_name in self.constrained_links_names: # extra links goals
            if link_name in goals_R:
                self.solver_goal_buf_R.links_goal_pose[link_name] = goals_R[link_name]
        self.solver.update_goal(self.solver_goal_buf_R)

        goal_update_host_ms = (perf_counter() - input_update_started) * 1000.0
        mpc_result = self.solver.step(self.current_state, max_attempts=2)
        recorder = getattr(self.solver, 'rollout_profiler', None)
        self.last_rollout_profile = recorder.last_report if recorder is not None else None
        if self.last_rollout_profile is not None:
            self.last_rollout_profile['goal_update_host_ms'] = goal_update_host_ms
        self.last_feasible = bool(mpc_result.metrics.feasible.all().item())
        self.last_constraint_failures = []
        if not self.last_feasible:
            safety = self.solver.solver.safety_rollout
            state = mpc_result.metrics.state
            if state is not None:
                checks = (
                    ('joint_bounds', safety.bound_constraint, state.state_seq),
                    ('environment_collision', safety.primitive_collision_constraint, state.robot_spheres),
                    ('self_collision', safety.robot_self_collision_constraint, state.robot_spheres),
                )
                for name, constraint, value in checks:
                    if constraint.enabled and bool((constraint.forward(value) != 0).any().item()):
                        self.last_constraint_failures.append(name)
            if not self.last_constraint_failures:
                self.last_constraint_failures.append('unclassified_constraint')
        action = mpc_result.js_action
        self.cmd_state_full = action
        return mpc_result.js_action

    def update_state(self, cu_js:JointState):
        if self.cmd_state_full is None:
            self.current_state.copy_(cu_js)
        else:
            current_state_partial = self.cmd_state_full.get_ordered_joint_state(
                self.solver.rollout_fn.joint_names
            )
            self.current_state.copy_(current_state_partial)
            self.current_state.joint_names = current_state_partial.joint_names

        self.current_state.copy_(cu_js)

    def get_policy_means(self) -> torch.Tensor:
        """Returning the mean values of the mpc policy ([Horizon x N actuated dofs] torch tensor) .
        Each entry entry i,j is the acceleration command for the joint j at the time step i (i.e. the i-th step in the horizon).
        The accelerations are then applied at every time step, in order to compute the constant velocity of each joint during state and therfore its target position at the end of this command.
        This target position will be sent to the articulation controller.

        Returns:
            policy means: torch.Tensor, [Horizon x N actuated dofs]
        """
        return self.solver.solver.optimizers[0].mean_action.squeeze(0)

    def get_estimated_plan(self, dof_names:list[str], n_col_spheres_valid:int, joints_state:SimpleNamespace, include_task_space:bool=True, n_steps:int=-1 , valid_spheres_only = True, naive:bool=False) -> Optional[dict]:
        """
        Get the H steps "estimated plan" for the robot of the mpc agent.
        By "estimated" we mean that mpc doesent really have a plan, so instead we use the mean of the mpc policy to estimate the plan,
        and then we "reverse" it (from acceleration to velocity to position) to get the estimated "plan" of the robot.

        Args:
            planner (MpcPlanner): the mpc planner
            include_task_space (bool):
                if True, return the plan in task space (All positions are in the world frame).
                Plan includes collision spheres plan (with valid spheres only or not), and the plan of robot links (each for its frame pose).
                else, return the plan in joint space (returns joint positions).

            n_steps (int): the number of steps in the plan. If -1, return the entire (full available horizon) plan. Defaults to -1.

            valid_spheres_only (bool): if True, return the plan with valid spheres only.

            joints_state: measured positions and velocities in UR5 joint order.


        Returns:
            torch.Tensor: the H steps plan.
        """
        def _broadcast_first_step_over_horizon(plan:torch.Tensor) -> torch.Tensor:
            """Broadcast a tensor to a given shape."""
            old_shape = plan.shape
            first_step = plan[0]
            return first_step.expand(old_shape) # make the first step repeat over the horizon

        def map_nested_tensors(d: dict, fn: Callable[[torch.Tensor], torch.Tensor]) -> dict:
            """Recursively apply fn to all tensor leaves in a nested dict."""
            out = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    out[k] = map_nested_tensors(v, fn)
                elif isinstance(v, torch.Tensor):
                    out[k] = fn(v)
                else:
                    raise TypeError(f"Unsupported value type at key '{k}': {type(v)}")
            return out

        pi_mpc_means = self.get_policy_means() # (H x num of joints) accelerations (each action is an acceleration vector)

        plan = {'joint_space':
                {
                    'acc': pi_mpc_means, # these are mpc policy means
                    'vel': torch.zeros_like(pi_mpc_means),
                    'pos': torch.zeros_like(pi_mpc_means)
                }
            }

        _wrap_mpc = self.solver.solver
        _arm_reacher = _wrap_mpc.safety_rollout
        _kinematics_model = _arm_reacher.dynamics_model
        _state_filter = _kinematics_model.state_filter
        filter_coefficients_solver = _state_filter.filter_coeff # READ ONLY: the original coefficients from the mpc planner (used only to read from. No risk that will be changed unexpectdely)
        control_dt_solver = _state_filter.dt # READ ONLY: the delta between steps in the trajectory, as set in solver. This is what the mpc assumes time delta between steps in horizon is.s


        # translate the plan from joint accelerations only to joint velocities and positions
        # js_state = self.get_curobo_joint_state() # current joint state (including pos, vel, acc)
        apply_js_filter = True # True: Reduce the step size from prev state to new state from 1 to something smaller (depends on the filter coefficients)
        custom_filter = False # True: Use a custom filter coefficients to play with the filter weights
        if apply_js_filter:
            if custom_filter:
                filter_coeff = FilterCoeff(0.01, 0.01, 0.0, 0.0) # custom one to play with the filter weights
            else:
                filter_coeff = filter_coefficients_solver # the one used by the mpc planner
        n_dofs = pi_mpc_means.shape[1]
        # dof_names = self.get_dof_names()
        js_state = JointState.from_numpy(dof_names, joints_state.positions[:n_dofs],
                                         joints_state.velocities[:n_dofs], tensor_args=self.solver.tensor_args)
        js_state_prev = None
        # js_state.jerk = torch.zeros_like(js_state.velocity) # we don't really need this for computations, but it has to be initiated to avoid exceptions in the filtering

        for h, action in enumerate(pi_mpc_means):
            if apply_js_filter:
                js_state = self._filter_joint_state(js_state_prev, js_state, filter_coeff)
            next_js_state = self._integrate_acc(action, js_state, control_dt_solver) # this will be the new joint state after applying the acceleration the mpc policy commands for this step for dt_planning seconds
            plan['joint_space']['vel'][h] = next_js_state.velocity.squeeze()
            plan['joint_space']['pos'][h] = next_js_state.position.squeeze()
            js_state = next_js_state # JointState(next_js_state.position, next_js_state.velocity, next_js_state.acceleration,js_state.joint_names, js_state.jerk)
            js_state_prev = js_state

        if include_task_space: # get plan in task space (robot spheres)
            # compute forward kinematics
            p_eeplan, q_eeplan, _, _, p_linksplan, q_linksplan, prad_spheresPlan = self.crm.forward(self.solver.tensor_args.to_device(plan['joint_space']['pos'])) # https://curobo.org/_api/curobo.cuda_robot_model.cuda_robot_model.html#curobo.cuda_robot_model.cuda_robot_model.CudaRobotModelConfig
            task_space_plan = {'ee': {'p': p_eeplan, 'q': q_eeplan}, 'links': {'p': p_linksplan, 'q': q_linksplan}, 'spheres': {'p': prad_spheresPlan[:,:,:3], 'r': prad_spheresPlan[:,:,3]}}
            plan['task_space'] = task_space_plan

            # remove spheres that are not valid (i.e. negative radius)
            if valid_spheres_only: # removes the (4) extra spheres reserved for simulating a picked object as part of the robot after picked
                plan['task_space']['spheres']['p'] = plan['task_space']['spheres']['p'][:, :n_col_spheres_valid]
                plan['task_space']['spheres']['r'] = plan['task_space']['spheres']['r'][:, :n_col_spheres_valid]


            # express in world frame:
            for key in plan['task_space'].keys():


                if isinstance(plan['task_space'][key], dict) and 'p' in plan['task_space'][key].keys():

                    self_transform = self.base_pose # [*list(self.p_R), *list(self.q_R)]
                    pKey = plan['task_space'][key]['p']
                    if 'q' in plan['task_space'][key].keys():
                        qKey = plan['task_space'][key]['q']
                    else:
                        qKey = torch.empty(pKey.shape[:-1] + torch.Size([4]), device=pKey.device)
                        qKey[...,:] = torch.tensor([1,0,0,0],device=pKey.device, dtype=pKey.dtype)  # [1,0,0,0] is the identity quaternion

                    # OPTIMIZED VERSION: Use ultra-fast specialized function
                    X_world = transform_poses_batched_optimized_for_spheres(torch.cat([pKey, qKey], dim=-1), self_transform)
                    pKey = X_world[...,:3]
                    qKey = X_world[...,3:]
                    plan['task_space'][key]['p'] = pKey
                    plan['task_space'][key]['q'] = qKey




            # take only the first n_steps
            if not n_steps == -1:
                plan = map_nested_tensors(plan, lambda x: x[:n_steps])
        if naive:
            plan = map_nested_tensors(plan, _broadcast_first_step_over_horizon)
        if self.graph_kinematics is not None and include_task_space:
            joints = self.solver.tensor_args.to_device(joints_state.positions[:n_dofs])
            plan['translational_manipulability'] = translational_manipulability(
                lambda q: self.graph_kinematics.forward(q)[0], joints)
        return plan

    def _filter_joint_state(self, js_state_prev:Union[JointState,None], js_state_new:JointState, filter_coefficients:FilterCoeff):
        """ Reducing the new state by a weighted sum of the previous state and the new state (like a step size to prevent sharp changes).

        # NOTE! Similar to integrate_acc, this is a cloned version of another function from original curobo code.
        As in integrate_acc, the logic of the function is the same as in the original function, and it was cloned to avoid changing the internal attributes and cause unexpected side effects.

        The original function is: filter_joint_state at curobo/src/curobo/util/state_filter.py (row 60)
        The original function is used by the mpc solver to reduce the sharpness of changes between following joint states, to simulate a smoother and more realistic robot movement () .
        Its invoking the blend() function at curobo/src/curobo/types/state.py row 170
        The goal of the original function is to reduce the new state by a weighted sum of the previous state and the new state (like a step size to prevent sharp changes).
        (If there is no previous state, it just returns the new state as the weighted sum is 100% of the new state)

        Motivation of implementing this function and not using the original one:
        Since there they save the previous state in the object itself, we had to clone the function to avoid changing the internal attributes and cause unexpected side effects.
        The original function is used with the coefficients of the FilterCoeff class, taken from "self.filter_coeff" in the JointState object (see call atrow 68 curobo/src/curobo/util/state_filter.py).
        (Similar to the motivation of implementing integrate_acc and not using the original one)
        Args:
            js_state_prev (JointState): the previous joint state (position, velocity, acceleration, jerk). (Jerk is not used though)
            js_state_new (JointState): the new joint state (position, velocity, acceleration, jerk). (Jerk is not used though)
            filter_coefficients (FilterCoeff): the filter coefficients. Replacing curobo/src/curobo/util/state_filter.py row 68 self.filter_coeff passed argument. For stable computations,
            use the original coefficients, which are saved in js_state_prev.filter_coeff. See example in get_estimated_plan() of the mpc autonomous franka example.

        Returns:
            JointState: A re-weighted joint state (blending the previous and new states).
        """
        if js_state_prev is None:
            return js_state_new

        # re-weighting the new state to be closer to the previous state
        js_state_new.position[:] = filter_coefficients.position * js_state_new.position + (1.0 - filter_coefficients.position) * js_state_prev.position
        js_state_new.velocity[:] = filter_coefficients.velocity * js_state_new.velocity + (1.0 - filter_coefficients.velocity) * js_state_prev.velocity
        js_state_new.acceleration[:] = filter_coefficients.acceleration * js_state_new.acceleration + (1.0 - filter_coefficients.acceleration) * js_state_prev.acceleration
        js_state_new.jerk[:] = filter_coefficients.jerk * js_state_new.jerk + (1.0 - filter_coefficients.jerk) * js_state_prev.jerk
        return js_state_new

    def _integrate_acc(self, acceleration: T_DOF,cmd_joint_state: JointState, dt_planning: float) -> JointState:
        """
        This function integrates the acceleration to get the velocity and position of the joint state.
        Given a joint state and an acceleration, it returns the next joint state after integrating the acceleration.

        NOTE! This function is a cloned version with no significant changes of the function "integrate_acc" in curobo/src/curobo/util/state_filter.py.
        The reason for cloning this is because when calling the original function, it changes internal attributes of the kinematics_model object and this is not something we wanted.
        All the changes we made here compared to the original function are just to avoid changing the internal attributes of the kinematics_model object.
        The logic of the function is the same as in the original function,
        The original function is called during the MPC solver step, in order to compute how the acceleration (which is the mpc policy action) in a given input joint state will affect the state and change the joints velocity and position,
        explained in more detail in the  "how it works" section below.





        How it works?
        First, the integration causes the next joint state's velocity to be the current velocity plus the acceleration times the time step.
        That means that we just change our cosntant velocity at previous state to a new constant velocity which is the previous velocity plus the acceleration times the duration of the step (dt_planning).
        Then, we compute the new joint position as the previous position plus the velocity times the duration of the step (dt_planning).

        Example:
            In:
                acceleration = [0.1, -0.2, -0.4, 0.5, 0.0, 0.4, 0.8] # the input command -(7 dof). rad/sec^2
                current_joint_state: # start state
                    .acceleration = [WE DONT CARE] (because we override it in the new state)
                    .velocity = [2.0, 0.4, 0.2, -0.4, -0.4, 1.5, 0.1] # the velocity of the joints at the start state (rad/sec)
                    .position = [-0.5, 0.0, 0.2, 0.0, -0.3, 0.2, 0.0] # the position of the joints at the start state (rad)

                dt_planning = 0.1 # normally less, 0.5 only for the example
            Out:
                new_joint_state.acceleration # the acceleration of the joints at the beginning of the next step:  [0.1, -0.2, -0.4, 0.5, 0.0, 0.4, 0.8] # copied from the input command
                new_joint_state.velocity # the velocity of the joints at the beginning of the next step: [2.01, 0.38, 0.16, -0.35, -0.4, 1.54, 0.18] (Way of computing: [2.0 + 0.1*0.1, 0.4 + -0.2*0.1, 0.2 + -0.4*0.1, -0.4 + 0.5*0.1, -0.4 + 0.0*0.1, 1.5 + 0.4*0.1, 0.1 + 0.8*0.1])
                new_joint_state.position # the position of the joints at the beginning of the next step: [-0.299,  0.038,  0.216, -0.035, -0.34 ,  0.354,  0.018] (Way of computing: [for i in range(len(current_joint_state.position)): current_joint_state.position[i] + new_joint_state.velocity[i]*0.1])


        Args:
            acceleration (T_DOF): A tensor of shape (num of dogs,) representing the acceleration action (command) to apply to the joint state.
            cmd_joint_state (JointState): some joint state of the robot to apply the acceleration to (contains it's current position, velocity, acceleration, jerk).
            dt_planning (float): the duration (in seconds) of the step to integrate the acceleration over. Necessary to determine the new state's position (after the acceleration to the joints was applied, and therefore the velocity is changed).
            Normally, set this to the the time you assume that elapses between each two consecutive steps in the control loop (for example in the MPC case btw, this is also the time that the planner considers between each two consecutive steps in the horizon, passed by step_dt in the MpcSolverConfig).


        Returns:
            JointState: The new joint state (the state at the beginning of the next step (at the end of the current step),
            after integrating the new acceleration for the duration of dt_planning).
        """
        next_joint_state = cmd_joint_state.clone() # next joint state after integrating the acceleration
        next_joint_state.acceleration[:] = acceleration # set the acceleration at the new state to the input command acceleration
        next_joint_state.velocity[:] = cmd_joint_state.velocity + next_joint_state.acceleration * dt_planning # compute the new velocity given the current velocity, the acceleration and the dt which means for how long the acceleration is applied
        next_joint_state.position[:] = cmd_joint_state.position + next_joint_state.velocity * dt_planning # compute the new position given the current position and the new velocity
        if cmd_joint_state.jerk is None:
            next_joint_state.jerk = acceleration * 0.0 # it's not used for computations, but it has to be initiated to avoid exceptions
        return next_joint_state

    def _get_solver(self) -> MpcSolver:
        return self.solver

    def _get_wrap_mpc(self) -> WrapMpc:
        return self._get_solver().solver

    def _get_safety_rollout(self) -> ArmReacher:
        return self._get_wrap_mpc().safety_rollout

    def _get_wrap_mpc_optimizer(self) -> ParallelMPPI:
        return self._get_wrap_mpc().optimizers[0]

    @torch.no_grad()
    def get_planned_ee_path_length(self):
        optimizer = self._get_wrap_mpc().optimizers[-1]
        positions = optimizer.get_best_ee_positions() if isinstance(optimizer, ParallelMPPI) else None
        if positions is None:
            return None
        start_state = self._get_safety_rollout().start_state
        start = self.solver.compute_kinematics(start_state).ee_pos_seq
        trajectory = torch.cat((start.unsqueeze(1), positions), dim=1)
        return torch.linalg.vector_norm(trajectory.diff(dim=1), dim=-1).sum().item()

    def _get_custom_arm_base_costs(self) -> dict:
        return self._get_wrap_mpc_optimizer().rollout_fn._custom_arm_base_costs

    def get_col_pred(self)->Optional[DynamicObsCollPredictor]:
        for instance in self._get_custom_arm_base_costs().values():
            if isinstance(instance, DynamicObsCost):
                return instance.col_pred
        raise ValueError("No col_pred found in the rollout_fn")

    def update_col_pred(self, plans_board, idx, col_pred_with, goal_errors, plans_lock:Optional[Lock]=None):

        def _get_rads_own():
            return plans_board[idx]['task_space']['spheres']['r'][0]

        def _get_rads_robotj(j):
            return plans_board[j]['task_space']['spheres']['r'][0]

        def _get_plan_robotj(j):
            return plans_board[j]['task_space']['spheres']

        col_pred = self.get_col_pred()

        if col_pred is None:
            return
        if not self.is_cpred_initialized:
            if plans_lock is not None:
                with plans_lock:
                    rads_own = _get_rads_own()
            else:
                rads_own = _get_rads_own()
            col_pred.set_own_rads(rads_own)
            self.is_cpred_initialized = True
        else:
            # Update positions for each robot that this robot collides with
            for j in col_pred_with:
                if plans_board[j] is None:
                    continue

                rad_spheres_robotj = _get_rads_robotj(j)
                col_pred.set_obs_rads_for_robot(j, rad_spheres_robotj) # assuming that they can be changed...
                H = self.particle_cfg_dict['model']['horizon']

                plan_robot_j = _get_plan_robotj(j)
                plan_robot_j_horizon = plan_robot_j['p'][:H]
                col_pred.update_robot_spheres(j, plan_robot_j_horizon)

                if col_pred.prior_rule == 'pose_wta' and goal_errors[idx] is not None:
                    subto_to_err = {}
                    for subto in col_pred.col_with_idx_map.keys(): # all agents colliding with
                        if goal_errors[subto] is not None:
                            p_err_subto, q_err_subto = goal_errors[subto]
                            subto_to_err[subto] = (p_err_subto, q_err_subto)

                    col_pred.pose_wta_conflict_resolution['own_errors'] = goal_errors[idx]
                    col_pred.pose_wta_conflict_resolution['subto_errors'] = subto_to_err
            if col_pred.neighbor_pruning.mode == 'gnn':
                col_pred.update_neighbor_graph(idx, plans_board)
