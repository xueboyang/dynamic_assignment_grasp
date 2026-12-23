import unittest
from types import SimpleNamespace

import numpy as np

from assignment_pipeline.types import ObjectObservation, StepResult
from dynamic_grasp_toolkit import Pose
from mr_storm.controller import GraspPlanner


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
