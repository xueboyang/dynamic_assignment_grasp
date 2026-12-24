import unittest
from types import SimpleNamespace

import numpy as np

from assignment_pipeline.types import ObjectObservation, StepResult
from dynamic_grasp_toolkit import Pose
from mr_storm.controller import GraspPlanner
from mr_storm.grasp_orientation import (grasp_candidates, minimum_joint_move_time,
                                       perpendicular_jaw_orientations)
from mr_storm.pick_place import PlacementState, on_platform


def _planner():
    planner = GraspPlanner.__new__(GraspPlanner)
    planner.observation_dt = 1/30
    planner.options = dict(descent_duration=.6, close_duration=.2, approach_height=.1,
                           lift_height=.1, grasp_tolerance_m=.025, grasp_tolerance_rad=.2,
                           planning_mode='sync')
    planner.poses = {'left': np.eye(4)}
    planner.requests = {'task': dict(
        selected_target=dict(tcp_transform=np.eye(4), object_position_m=[0., 0., 0.],
                             object_quaternion_wxyz=[1., 0., 0., 0.]),
        trajectory_revision=1)}
    planner.observed_objects = {}
    planner.lift_goals = {}
    planner.command_keys = {}
    planner.moving = set()
    planner.states = {'left': (np.zeros(6), np.zeros(6))}
    planner.applied_widths = {}
    planner.records = []
    planner.stats = {}
    planner.grasp_baseline_z = {}
    planner.physical_lift_candidates = set()
    return planner


class _Arm:
    def __init__(self):
        self.width_commands = []
        self.actual_width = .09

    def command(self, positions, velocities):
        pass

    def set_width(self, width):
        self.width_commands.append(width)

    def width(self):
        return self.actual_width


class _Fleet:
    def __init__(self, action=None):
        self.action = action or dict(q=np.zeros(6), dq=np.zeros(6), ddq=np.zeros(6),
                                     best_acceleration=np.zeros((20, 6)),
                                     planned_ee_path_length_m=0., mpc_wall_ms=1.)

    def step(self, frame, states, commands, stats):
        return {name: dict(self.action) for name in commands}


def _task():
    return SimpleNamespace(grasp_time=3., finish_time=4.4, task_id='task', robot_id='left', object_id='box',
                           failure_reason=None, grasp_checked=True, grasp_confirmed=False,
                           approach_reached=True, close_started_at=None)


class DeadlineCostTest(unittest.TestCase):
    def test_deadline_weights_prioritize_early_arrival_and_saturate_when_late(self):
        from mr_storm.deadline_cost import deadline_weights
        times = np.array([0., .03, .07, .11, .15])
        far = deadline_weights(times, .6, .6, 2., 4.)
        near = deadline_weights(times, .07, .6, 2., 4.)
        late = deadline_weights(times, -.1, .6, 2., 4.)
        self.assertEqual(near[0], 1.)
        self.assertTrue(np.all(near[1:] > far[1:]))
        self.assertAlmostEqual(near[2], near[-1])
        np.testing.assert_allclose(late[1:], 7.)
        # Equal unweighted totals, but a trajectory that reaches the
        # target before the deadline wins the weighted comparison.
        earlier = np.array([5., 4., 0., 0., 0.])
        later = np.array([5., 0., 4., 0., 0.])
        self.assertLess(earlier @ near, later @ near)

    def test_pose_cost_weighting_and_reset(self):
        import torch
        from curobo.types.base import TensorDeviceType
        from mr_storm.deadline_cost import DescentTimeWeights
        tensor_args = TensorDeviceType(device=torch.device('cpu'))
        cost = DescentTimeWeights(tensor_args, [.01, .03, .04, .04], .6, 2., 4.)
        details = cost.set_remaining_time(.07)
        self.assertAlmostEqual(details['rollout_horizon_s'], .11)
        self.assertEqual(details['deadline_node_index'], 2)
        raw = torch.ones((3, 4))
        self.assertGreater(float(cost.apply(raw)[:, -1].min()), 1.)
        torch.testing.assert_close(cost.apply(raw)[0], cost.apply(raw)[1])
        torch.testing.assert_close(raw, torch.ones_like(raw))
        cost.set_remaining_time(None)
        self.assertIs(cost.apply(raw), raw)

    def test_intercept_clearance_decreases_until_grasp_time(self):
        import torch
        from curobo.types.base import TensorDeviceType
        from mr_storm.deadline_cost import DescentTimeWeights
        cost = DescentTimeWeights(TensorDeviceType(device=torch.device('cpu')),
                                  [.01,.1,.1,.1], .2, 2., 4.)
        cost.set_remaining_time(.25, .1, 3000.)
        zero = torch.zeros((2,4))
        scores = cost.apply(zero, zero, torch.zeros((1,1)))
        self.assertGreater(float(scores[0,1]), float(scores[0,2]))
        self.assertEqual(float(scores[0,3]),0.)
        self.assertEqual(float(scores[0,0]),0.)
        cost.set_remaining_time(None)
        self.assertIs(cost.apply(zero), zero)

    def test_descent_command_reports_both_deadlines(self):
        planner = _planner()
        planner.options['descent_deadline'] = dict(urgency_gain=2., deadline_gain=4.)
        planner.poses['left'][2, 3] = .1
        command = planner._target(_task(), 2.8)
        self.assertEqual(command['phase'], 'descend')
        self.assertAlmostEqual(command['grasp_time_remaining_s'], .2)
        self.assertAlmostEqual(command['latest_close_remaining_s'], 4.4-.2-1/30-2.8)
        command = planner._target(_task(), 3.2)
        self.assertLess(command['grasp_time_remaining_s'], 0.)
        self.assertGreater(command['latest_close_remaining_s'], 0.)


class InterceptPlaceTest(unittest.TestCase):
    def _intercept(self):
        planner = _planner()
        planner.requires_placement = True
        planner.placement_states = {}
        planner.options.update(placement_reserve_s=3., release_duration_s=.4)
        planner.placement_zones = {'left': dict(center=[.18,.38,.05], size=[.22,.32,.10],
                                               slots=[[.18,.38,.22]], surface_z_m=.1)}
        planner.models = {'left': SimpleNamespace(home=np.eye(4), q_ref=np.zeros(6), ik=lambda *_: np.zeros(6))}
        task = _task()
        task.finish_time = 7.
        return planner, task

    def test_intercept_follows_vns_schedule_without_observed_target_tracking(self):
        planner, task = self._intercept()
        task.approach_reached = False
        planner.observed_objects = {'box': Pose(2., [0., .06, 0.], [1.,0.,0.,0.])}
        early = planner._target(task, 2.)
        self.assertEqual(early['phase'], 'intercept')
        self.assertAlmostEqual(early['goal'][2, 3], planner.options['approach_height'])
        self.assertEqual(early['width_m'], .09)
        planner.poses['left'] = early['goal'].copy()
        descent = planner._target(task, 2.2)
        self.assertEqual(descent['phase'], 'descend')
        self.assertEqual(descent['width_m'], .09)
        np.testing.assert_allclose(descent['goal'], np.eye(4))
        self.assertTrue(task.descent_started)
        planner.poses['left'] = np.eye(4)
        planner.poses['left'][2, 3] = .05
        midway = planner._target(task, 2.5)
        self.assertEqual(midway['phase'], 'descend')
        self.assertIsNone(task.failure_reason)
        planner.poses['left'] = descent['goal'].copy()
        task.close_started_at = 2.8
        planner.observed_objects = {'box': Pose(2.9, [0., .06, 0.], [1.,0.,0.,0.])}
        closing = planner._target(task, 2.9)
        self.assertEqual(closing['phase'], 'close')
        self.assertEqual(closing['width_m'], .045)
        np.testing.assert_allclose(closing['goal'], np.eye(4))
        planner.observed_objects = {'box': Pose(3., [0., 0., 0.], [1.,0.,0.,0.])}
        observation = ObjectObservation(planner.observed_objects['box'], (0., 0., 0.))
        self.assertTrue(planner.at_grasp(task, observation))

    def test_intercept_fails_if_pregrasp_arrival_misses_schedule(self):
        planner, task = self._intercept()
        task.approach_reached = False
        planner.observed_objects = {'box': Pose(2.2, [0., 0., 0.], [1.,0.,0.,0.])}
        planner.poses['left'][2, 3] = .3
        command = planner._target(task, 2.2)
        self.assertEqual(command['phase'], 'intercept')
        self.assertEqual(task.failure_reason, 'PREGRASP_ARRIVAL_MISSED')

    def test_intercept_fails_if_descent_misses_close_start(self):
        planner, task = self._intercept()
        task.approach_reached = True
        task.descent_started = True
        planner.observed_objects = {'box': Pose(2.8, [0., 0., 0.], [1.,0.,0.,0.])}
        planner.poses['left'][2, 3] = .05
        command = planner._target(task, 2.8)
        self.assertEqual(command['phase'], 'descend')
        self.assertEqual(task.failure_reason, 'DESCENT_NOT_COMPLETED')

    def test_grasp_candidates_keep_closing_axis_perpendicular_to_conveyor(self):
        class _Model:
            home = np.eye(4)
            q_ref = np.zeros(6)
            limits = SimpleNamespace(velocity=np.ones(6), acceleration=np.ones(6))

            @staticmethod
            def fk(q):
                return np.eye(4)

            @staticmethod
            def ik(target, seed):
                return np.zeros(6)

        target = np.eye(4)
        target[:3, :3] = np.diag([1., -1., -1.])
        item = dict(robot_id='left', selected_target=dict(tcp_transform=target))
        options = grasp_candidates(item, _Model(), np.zeros(6), .1, .1,
                                   lambda robot_id, joints: np.zeros((len(joints), 1, 4)),
                                   direct=False, conveyor_direction=(0., 1., 0.))
        self.assertEqual({candidate.yaw_deg for candidate in options}, {0, 180})
        self.assertTrue(all(candidate.jaw_motion_alignment < 1e-9 for candidate in options))
        self.assertTrue(all(candidate.q_pregrasp.shape == (6,) and
                            candidate.q_grasp.shape == (6,) and
                            candidate.q_lift.shape == (6,) for candidate in options))
        self.assertTrue(all(candidate.minimum_pregrasp_time_s == 0. for candidate in options))

    def test_minimum_joint_move_time_respects_velocity_and_acceleration(self):
        limits = SimpleNamespace(velocity=np.full(6, 2.), acceleration=np.full(6, 5.))
        start, target = np.zeros(6), np.zeros(6)
        target[0] = .2       # acceleration-limited
        target[1] = 2.       # velocity-limited
        self.assertAlmostEqual(minimum_joint_move_time(start, target, limits), 1.4)
        target[:] = 0.
        target[0] = .2
        self.assertAlmostEqual(minimum_joint_move_time(start, target, limits), .4)

    def test_ready_orientation_keeps_jaw_perpendicular_to_conveyor(self):
        motion = np.array([0., 1., 0.])
        for orientation in perpendicular_jaw_orientations(motion):
            self.assertLess(abs(float(orientation[:, 0] @ motion)), 1e-12)
            np.testing.assert_allclose(orientation[:, 2], [0., 0., -1.])
            self.assertAlmostEqual(np.linalg.det(orientation), 1.)

    def test_transfer_requires_physical_lift_and_release_requires_settled_object(self):
        planner, task = self._intercept()
        planner.scene = None
        task.grasp_confirmed = True
        planner.observed_objects = {'box': Pose(3.2, [0.,0.,.205], [1.,0.,0.,0.])}
        command = planner._target(task, 3.2)
        self.assertEqual(command['phase'], 'lift')
        state = planner.placement_states[task.task_id]
        planner.poses['left'] = state.lift_goal.copy()
        planner.applied_widths['left'] = .05
        lifted = ObjectObservation(Pose(3.5,[0.,0.,.305],[1.,0.,0.,0.]), (0.,0.,0.))
        self.assertIsNone(planner.after_grasp(task, lifted, 3.5))
        self.assertEqual(planner._target(task, 3.5)['phase'], 'transfer')
        planner.poses['left'] = state.release_goal.copy()
        carried = ObjectObservation(Pose(4.,[.18,.38,.215],[1.,0.,0.,0.]), (0.,0.,0.))
        self.assertIsNone(planner.after_grasp(task, carried, 4.))
        self.assertEqual(planner._target(task, 4.)['width_m'], .09)
        state.release_started_at = 4.
        planner.applied_widths['left'] = .09
        settled = ObjectObservation(Pose(4.5,[.18,.38,.125],[1.,0.,0.,0.]), (0.,0.,0.))
        self.assertFalse(on_platform(carried, planner.placement_zones['left'], [.18,.38,.22]))
        self.assertTrue(planner.after_grasp(task, settled, 4.5))

    def test_static_waiting_arm_gets_avoidance_command(self):
        planner, task = self._intercept()
        planner.scene = None
        planner.fleet = _Fleet()
        planner.static_wait_avoidance = True
        planner.wait_goals = {'left': np.eye(4), 'right': np.eye(4)}
        planner.poses['right'] = np.eye(4)
        planner.states['right'] = (np.zeros(6), np.zeros(6))
        planner.control(SimpleNamespace(time=2., objects={}, frame=0), {'task':task}, StepResult(2.))
        self.assertEqual(len(planner.records), 2)
        self.assertEqual([row['phase'] for row in planner.records], ['intercept', 'avoid'])
        self.assertEqual([row['priority_role'] for row in planner.records], ['task','yield'])


class GraspControlTest(unittest.TestCase):
    def test_close_phase_commands_real_gripper_joints(self):
        planner = _planner()
        arm = _Arm()
        planner.scene = SimpleNamespace(arms={'left': arm})
        planner.fleet = _Fleet()
        planner.observed_objects = {'box': Pose(3., [0., 0., 0.], [1., 0., 0., 0.])}
        frame = SimpleNamespace(time=3., frame=0, objects={})

        planner.control(frame, {'task': _task()}, StepResult(3.))

        self.assertEqual(arm.width_commands, [.045])
        self.assertEqual(planner.applied_widths['left'], .045)
        self.assertEqual(planner.records[0]['status'], 'COMMAND')
        self.assertEqual(planner.records[0]['gripper_width_m'], .045)

    def test_infeasible_hold_does_not_reopen_closed_gripper(self):
        planner = _planner()
        arm = _Arm()
        planner.scene = SimpleNamespace(arms={'left': arm})
        planner.fleet = _Fleet({'constraint_failures': ['joint_limit']})
        planner.observed_objects = {'box': Pose(3., [0., 0., 0.], [1., 0., 0., 0.])}
        planner.applied_widths = {'left': .045}
        planner.moving = {'left'}
        frame = SimpleNamespace(time=3., frame=0, objects={})

        planner.control(frame, {'task': _task()}, StepResult(3.))

        self.assertEqual(arm.width_commands, [.045])
        self.assertEqual(planner.applied_widths['left'], .045)
        self.assertEqual(planner.records[0]['status'], 'HOLD_INFEASIBLE')
        self.assertEqual(planner.records[0]['gripper_width_m'], .045)

    def test_close_tracks_moving_block_and_lift_keeps_its_goal(self):
        planner = _planner()
        planner.requests['task']['selected_target'].update(
            tcp_transform=np.array([[1., 0., 0., .5], [0., 1., 0., 0.],
                                    [0., 0., 1., .205], [0., 0., 0., 1.]]),
            object_position_m=[.5, 0., .205])
        task = _task()
        planner.observed_objects = {'box': Pose(3.05, [.5, .03, .205], [1., 0., 0., 0.])}

        task.close_started_at = 3.05
        close = planner._target(task, 3.05)
        self.assertEqual(close['phase'], 'close')
        np.testing.assert_allclose(close['goal'][:3, 3], [.5, .03, .205])

        task.grasp_confirmed = True
        lift = planner._target(task, 3.3)
        self.assertEqual(lift['phase'], 'lift')
        np.testing.assert_allclose(lift['goal'][:3, 3], [.5, .03, .305])
        planner.observed_objects['box'] = Pose(3.33, [.5, .08, .205], [1., 0., 0., 0.])
        np.testing.assert_allclose(planner._target(task, 3.33)['goal'], lift['goal'])

    def test_late_grasp_keeps_fingers_open_until_pose_reached(self):
        planner = _planner()
        task = _task()
        task.approach_reached = False
        planner.poses['left'][2, 3] = .3
        self.assertEqual(planner._target(task, 3.05)['phase'], 'approach')
        planner.poses['left'][2, 3] = .1
        self.assertEqual(planner._target(task, 3.1)['phase'], 'descend')
        planner.poses['left'][2, 3] = .04
        command = planner._target(task, 3.3)
        self.assertEqual(command['phase'], 'descend')
        self.assertEqual(command['width_m'], .09)
        observation = ObjectObservation(Pose(3.3, [0., 0., 0.], [1., 0., 0., 0.]), (0., 0., 0.))
        self.assertIsNone(planner.at_grasp(task, observation))
        planner.poses['left'][2, 3] = .01
        self.assertEqual(planner._target(task, 3.5)['phase'], 'close')
        task.close_started_at = 3.5
        self.assertIsNone(planner.at_grasp(task, observation))
        observation = ObjectObservation(Pose(3.7, [0., 0., 0.], [1., 0., 0., 0.]), (0., 0., 0.))
        self.assertTrue(planner.at_grasp(task, observation))

    def test_missed_grasp_fails_when_reservation_can_no_longer_fit_closure(self):
        planner = _planner()
        planner.poses['left'][0, 3] = .03
        task = _task()
        observation = ObjectObservation(Pose(4.2, [0., 0., 0.], [1., 0., 0., 0.]), (0., 0., 0.))
        self.assertFalse(planner.at_grasp(task, observation))


if __name__ == '__main__':
    unittest.main()
