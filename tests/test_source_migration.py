"""Conveyor integration contracts. Native smoke tests require the compiled cuRobo kernels."""
import hashlib
import json
import os
import unittest
from types import SimpleNamespace

import numpy as np
import yaml
import yourdfpy

from _bootstrap import ROOT
from assignment_pipeline import PipelineConfig
from assignment_pipeline.types import ObservationFrame, StepResult
from conveyor_scene.kinematics import Limits, SerialArm
from mr_storm import GraspPlanner
from mr_storm.controller import validate


def configuration():
    settings = json.loads((ROOT/'config.mrstorm.json').read_text(encoding='utf-8'))
    options = settings.pop('mr_storm')
    return PipelineConfig.from_dict(settings), options


class SourceMigrationTests(unittest.TestCase):
    def test_source_integrity(self):
        manifest = json.loads((ROOT/'source_manifest.json').read_text(encoding='utf-8'))
        for name, original in manifest.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), original['sha256'])

    def test_urdf_matches_world_tcp_of_both_arms(self):
        data = json.loads((ROOT/'conveyor_scene/demo_calibration.json').read_text(encoding='utf-8'))
        kin = yaml.safe_load((ROOT/'mr_storm/configs/ur5.yml').read_text(encoding='utf-8'))['robot_cfg']['kinematics']
        path = ROOT/'third_party/curobo/src/curobo/content/assets'/kin['urdf_path']
        robot = yourdfpy.URDF.load(str(path), load_meshes=False)
        self.assertEqual(robot.actuated_joint_names, kin['cspace']['joint_names'])
        self.assertEqual(sum(map(len, kin['collision_spheres'].values())), 32)
        robot.update_cfg(kin['cspace']['retract_config'])
        for link, spheres in kin['collision_spheres'].items():
            transform = robot.get_transform(link)
            for sphere in spheres:
                center = transform[:3, :3] @ sphere['center'] + transform[:3, 3]
                self.assertGreater(center[2] - sphere['radius'], 0., link)
        for arm in data['robots'].values():
            model = SerialArm(arm['axes'], arm['points'], arm['home'], arm['q_ref'], Limits(**arm['joint_limits']))
            for q in np.random.default_rng(42).uniform(-2., 2., (50, 6)):
                robot.update_cfg(q)
                world = np.array(arm['base_pose']) @ robot.get_transform(kin['ee_link'])
                np.testing.assert_allclose(world, model.fk(q), rtol=0, atol=5e-6)

    def test_config_and_clock(self):
        cfg, options = configuration()
        for mode in ('full', 'batched_full', 'distance', 'gnn'):
            validate(cfg, dict(options, neighbor_pruning=dict(mode=mode)), 30.)
        with self.assertRaises(ValueError):
            validate(cfg, dict(options, horizon=100), 30.)
        with self.assertRaises(ValueError):
            validate(PipelineConfig(), options, 30.)

    def test_approach_close_lift_and_cancel(self):
        _, options = configuration()
        planner = GraspPlanner.__new__(GraspPlanner)
        planner.options = options
        planner.poses = {'left': np.eye(4)}
        planner.requests = {'task': dict(selected_target=dict(tcp_transform=np.eye(4)), trajectory_revision=2)}
        planner.observed_objects = {}
        planner.lift_goals = {}
        planner.selected_grasps = {}
        task = SimpleNamespace(grasp_time=3., task_id='task', robot_id='left', object_id='box',
                               approach_reached=False, grasp_confirmed=False, close_started_at=None)
        self.assertEqual(planner._target(task, 1.)['phase'], 'approach')
        planner.poses['left'][2, 3] = options['approach_height']
        self.assertEqual(planner._target(task, 2.9)['phase'], 'descend')
        planner.poses['left'][2, 3] = 0.
        self.assertEqual(planner._target(task, 3.)['phase'], 'close')
        task.grasp_confirmed = True
        self.assertEqual(planner._target(task, 3.3)['phase'], 'lift')
        planner.cancel('task')
        self.assertFalse(planner.requests)

    @unittest.skipUnless(os.environ.get('MRSTORM_NATIVE_TEST') == '1', 'Enable with MRSTORM_NATIVE_TEST=1')
    def test_native_descent_deadline(self):
        from assignment_pipeline.types import ObjectObservation
        from dynamic_grasp_toolkit import Pose

        data = json.loads((ROOT/'conveyor_scene/demo_calibration.json').read_text(encoding='utf-8'))
        cfg, options = configuration()
        options['descent_deadline'] = dict(urgency_gain=2., deadline_gain=4.)
        options['profiling']['warmup_steps'] = 0
        planner = GraspPlanner(data['robots'], data['layout'], cfg, options, None, 30., 2)
        name = next(iter(planner.models))
        target = planner.models[name].fk(planner.states[name][0])
        target[2, 3] -= .03
        object_pose = Pose(0., [.5, -.7, .205], [1., 0., 0., 0.])
        planner.requests['deadline'] = dict(
            selected_target=dict(tcp_transform=target, object_position_m=object_pose.position,
                                 object_quaternion_wxyz=[1., 0., 0., 0.]),
            trajectory_revision=1)
        task = SimpleNamespace(grasp_time=.2, finish_time=1.6, robot_id=name, task_id='deadline',
                               object_id='box', failure_reason=None, grasp_checked=False,
                               approach_reached=True, grasp_confirmed=False, close_started_at=None)
        frame = ObservationFrame(0, 0., 0., {'box': ObjectObservation(object_pose, (0., 0., 0.))})
        try:
            planner.observe(frame)
            planner.control(frame, {'deadline': task}, StepResult(0.))
            row = planner.records[0]
            self.assertEqual(row['phase'], 'descend')
            self.assertIn(row['status'], ('COMMAND', 'HOLD_INFEASIBLE'))
            self.assertAlmostEqual(row['descent_deadline']['grasp_time_remaining_s'], .2)
            self.assertGreater(row['descent_deadline']['deadline_pose_weight_max'], 1.)
            rollout = planner.fleet.planners[name].solver.solver.optimizers[0].rollout_fn
            self.assertIs(rollout.goal_cost, planner.fleet.deadline_costs[name])
        finally:
            planner.close()

    @unittest.skipUnless(os.environ.get('MRSTORM_NATIVE_TEST') == '1', 'Enable with MRSTORM_NATIVE_TEST=1')
    def test_native_static_intercept_and_yield(self):
        from assignment_pipeline.types import ObjectObservation
        from dynamic_grasp_toolkit import Pose
        data = json.loads((ROOT/'conveyor_scene/demo_calibration.json').read_text(encoding='utf-8'))
        settings = json.loads((ROOT/'config.mrstorm_intercept_place_static.json').read_text(encoding='utf-8'))
        options = settings.pop('mr_storm')
        cfg = PipelineConfig.from_dict(settings)
        planner = GraspPlanner(data['robots'], data['layout'], cfg, options, None, 30., 2)
        self.assertEqual(planner.fleet.effective_cost_options['pose_weight'][:2],
                         [float(options['rotation_weight']), float(options['position_weight'])])
        name = 'left'
        target = planner.models[name].fk(planner.states[name][0])
        target[2,3] -= .03
        object_pose = Pose(0., [.5,-.7,.205], [1.,0.,0.,0.])
        planner.requests['intercept'] = dict(
            selected_target=dict(tcp_transform=target, object_position_m=object_pose.position,
                                 object_quaternion_wxyz=[1.,0.,0.,0.]), trajectory_revision=1)
        task = SimpleNamespace(grasp_time=2.2, finish_time=7., robot_id=name, task_id='intercept',
                               object_id='box', failure_reason=None, grasp_checked=False,
                               approach_reached=False, grasp_confirmed=False, close_started_at=None)
        frame = ObservationFrame(0, 0., 0., {'box': ObjectObservation(object_pose, (0.,0.,0.))})
        try:
            planner.observe(frame)
            planner.control(frame, {'intercept':task}, StepResult(0.))
            self.assertEqual([row['phase'] for row in planner.records], ['intercept','avoid'])
            self.assertEqual([row['priority_role'] for row in planner.records], ['task','yield'])
            self.assertEqual(planner.fleet.priority_errors, [(1.,0.),(3.,0.)])
            self.assertFalse(planner.records[0]['descent_deadline']['early_clearance_enabled'])
            self.assertEqual(planner.fleet.effective_cost_options['wta_trust'], 1.)
            self.assertEqual(planner.records[1]['peer_plan_frames'][0], 0)
        finally:
            planner.close()

    @unittest.skipUnless(os.environ.get('MRSTORM_NATIVE_TEST') == '1', 'Enable with MRSTORM_NATIVE_TEST=1')
    def test_native_control(self):
        data = json.loads((ROOT/'conveyor_scene/demo_calibration.json').read_text(encoding='utf-8'))
        cfg, options = configuration()
        options['profiling']['warmup_steps'] = 0
        for mode in ('full', 'batched_full', 'distance', 'gnn'):
            with self.subTest(mode=mode):
                options['neighbor_pruning'] = dict(mode=mode)
                planner = GraspPlanner(data['robots'], data['layout'], cfg, options, None, 30., 2)
                tasks = {}
                for name, model in planner.models.items():
                    target = model.home.copy()
                    target[2, 3] -= options['approach_height']-.01
                    planner.requests[name] = dict(selected_target=dict(tcp_transform=target), trajectory_revision=1)
                    tasks[name] = SimpleNamespace(grasp_time=3., robot_id=name, task_id=name,
                                                  object_id=name, failure_reason=None, grasp_checked=False,
                                                  approach_reached=False, grasp_confirmed=False, close_started_at=None)
                from assignment_pipeline.types import ObjectObservation
                from dynamic_grasp_toolkit import Pose
                objects = {name: ObjectObservation(Pose(0., [.5, -.7, .205], [1., 0., 0., 0.]), (0., 0., 0.))
                           for name in tasks}
                for tick in range(2):
                    frame = ObservationFrame(tick, tick/30., tick/30., objects)
                    planner.observe(frame)
                    planner.control(frame, tasks, StepResult(frame.time))
                self.assertEqual(len(planner.records), 4)
                for row in planner.records:
                    self.assertEqual(row['status'], 'COMMAND', row.get('constraint_failures'))
                    self.assertEqual(np.shape(row['best_acceleration']), (options['horizon'], 6))
                for name in tasks:
                    reports = planner.stats['agent_'+name]['rollout_timing']
                    self.assertEqual(len(reports), 2)
                    for _, report in reports:
                        penalties = [stage for stage in report['stages'] if stage['stage']=='robot_collision_penalty']
                        self.assertGreaterEqual(len(penalties), options['iterations'])
                        self.assertTrue(all(stage['candidate_neighbors']==1 for stage in penalties))
