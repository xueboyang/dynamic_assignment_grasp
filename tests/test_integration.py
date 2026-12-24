from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import _bootstrap

from assignment_pipeline import AssignmentCoordinator, PipelineConfig
from assignment_pipeline.types import ObjectObservation, ObservationFrame, TimeWindow, Task, ObjectPoseSequence
from assignment_pipeline.prediction import PredictionBank
from assignment_pipeline.reachability import predict_windows
from assignment_pipeline.targets import TargetGenerator
from assignment_pipeline.vns import VnsSession, decode_route, solve_schedule
from assignment_pipeline.observations import read_observations
from dynamic_grasp_toolkit import Pose
from conveyor_scene.kinematics import SerialArm, UR5_READY, Limits
from conveyor_scene.placement import CONVEYOR_DIRECTION


WORKSPACE = dict(target_region=[[.1,-1,.1],[1.5,1,.5]],object_center_sphere_center=[.5,0,.2],radius=3.)


def frame(index, count=4, *, hz=50, shift_object=None, velocity=0.):
    now = index/hz
    objects = {}
    for i in range(count):
        x = .4+.05*i+(.3 if f'object_{i}' == shift_object else 0.)
        objects[f'object_{i}'] = ObjectObservation(Pose(now,[x,0,.207],[1,0,0,0]),(velocity,0,0))
    return ObservationFrame(index,now,now,objects)


class ReachabilityAndVNSTests(unittest.TestCase):
    def test_initial_tcp_closing_axis_is_perpendicular_to_conveyor(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'conveyor_scene/demo_calibration.json')
                          .read_text(encoding='utf-8'))
        for arm in data['robots'].values():
            model = SerialArm(arm['axes'], arm['points'], arm['home'], arm['q_ref'],
                              Limits(**arm['joint_limits']))
            pose = model.fk(UR5_READY)
            self.assertAlmostEqual(float(pose[:3, 0] @ CONVEYOR_DIRECTION), 0., places=5)
            np.testing.assert_allclose(np.abs(pose[:3, 2]), [0., 0., 1.], atol=5e-3)
            self.assertLess(pose[2, 2], 0.)

    def test_nonmonotonic_curve_keeps_two_disconnected_windows(self):
        class Forecast:
            origin_time = 0.
            horizon = 1.
            def predict(self,time):
                return Pose(time,[abs(time-.5),0,.2],[1,0,0,0])
        workspace = dict(target_region=[[.3,-1,.1],[.5,1,.3]],object_center_sphere_center=[0,0,0],radius=3.)
        windows,_ = predict_windows({'object':Forecast()},{'robot':workspace},10.,15.)
        self.assertEqual(len(windows['object','robot']),2)
        self.assertAlmostEqual(windows['object','robot'][0].end,.2)
        self.assertAlmostEqual(windows['object','robot'][1].start,.8)
        self.assertFalse(any(window.contains(.5) for window in windows['object','robot']))

    def test_decoder_waits_for_next_component_instead_of_using_gap(self):
        self.assertEqual(decode_route(('a','b'),{'a':((0,2),(8,10)),'b':((0,20),)},5,5),(8,13))
        cfg = replace(PipelineConfig(),task_duration=.1,post_task_wait=0.,deadline=3.,planning_lead=0.)
        plan = solve_schedule({('a','robot'):(TimeWindow(0,.2),TimeWindow(.8,1.))},
            {'robot':.5},0.,10.,0.,VnsSession(),cfg)
        self.assertAlmostEqual(plan[0]['start'],.8)

    def test_original_three_second_plus_two_second_robot_occupancy(self):
        cfg = replace(PipelineConfig(),planning_lead=0.,prediction_horizon=12.)
        windows = {(name,'robot'):(TimeWindow(0.,12.),) for name in ['a','b','c']}
        plan = solve_schedule(windows,{'robot':0.},0.,10.,0.,VnsSession(),cfg)
        self.assertEqual(len(plan),3)
        self.assertEqual(sorted(task['start'] for task in plan),[0.,5.,10.])
        self.assertEqual(max(task['finish'] for task in plan),13.)

    def test_busy_time_is_specific_to_each_robot(self):
        cfg = replace(PipelineConfig(),task_duration=.1,post_task_wait=0.,deadline=3.,planning_lead=0.)
        windows = {('a',r):(TimeWindow(0.,1.),) for r in ['busy','free']}
        plan = solve_schedule(windows,{'busy':5.,'free':0.},0.,10.,0.,VnsSession(),cfg)
        self.assertEqual(plan[0]['robot'],'free')
        self.assertEqual(plan[0]['start'],0.)


class PredictionAndInputTests(unittest.TestCase):
    def test_csv_reported_velocity_does_not_drive_ar_forecasts(self):
        a,b = PredictionBank(PipelineConfig(),50.),PredictionBank(PipelineConfig(),50.)
        for i in range(51):
            a.update(frame(i,1,velocity=0.))
            b.update(frame(i,1,velocity=100.))
        pa = a.snapshot(['object_0'],1.)['object_0'].predict(1.7)
        pb = b.snapshot(['object_0'],1.)['object_0'].predict(1.7)
        np.testing.assert_array_equal(pa.position,pb.position)
        np.testing.assert_array_equal(pa.quaternion,pb.quaternion)

    def test_30hz_automatic_updates_and_incompatible_explicit_interval(self):
        bank = PredictionBank(PipelineConfig(),30.)
        for i in range(31):
            bank.update(frame(i,1,hz=30))
        self.assertIn('object_0',bank.snapshot(['object_0'],1.))
        with self.assertRaises(ValueError):
            PredictionBank(replace(PipelineConfig(),rls_update_interval=.02),30.)

    def test_missing_orientation_requires_explicit_assumption_and_grid_clock_is_recorded(self):
        with tempfile.TemporaryDirectory(prefix='input_test_',dir=_bootstrap.ROOT/'tests') as name:
            root = Path(name).resolve()
            self.assertTrue(root.is_relative_to((_bootstrap.ROOT/'tests').resolve()))
            with (root/'motion.csv').open('w',newline='',encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['frame','time_seconds','object','x','y','z','vx','vy','vz'])
                writer.writerow([1,1/30+1e-8,'a',.4,0,.2,0,0,0])
            with self.assertRaises(ValueError):
                list(read_observations(root,30.))
            observed = list(read_observations(root,30.,assume_upright=True))[0]
            self.assertEqual(observed.time,1/30)
            self.assertNotEqual(observed.raw_time,observed.time)
            self.assertEqual(observed.objects['a'].orientation_source,'explicit_assumed_identity')


class HandoffAndCoordinatorTests(unittest.TestCase):
    def coordinator(self, config=None):
        return AssignmentCoordinator({'left':WORKSPACE,'right':WORKSPACE},
            [f'object_{i}' for i in range(4)],50.,config)

    def test_warmup_sparse_targets_and_requests_before_execution(self):
        coordinator = self.coordinator()
        for i in range(50):
            self.assertIsNone(coordinator.step(frame(i)).packet)
        result = coordinator.step(frame(50))
        self.assertEqual(len(result.packet['assignments']),2)
        for assignment in result.packet['assignments']:
            self.assertGreater(assignment['task_start_time'],result.time)
            self.assertLessEqual(assignment['grasp_time'],2.)
            self.assertLessEqual(len(assignment['candidate_targets']),3)
            self.assertEqual(sum(target['selected'] for target in assignment['candidate_targets']),1)
            for target in assignment['candidate_targets']:
                a,b = assignment['reachable_grasp_window']
                self.assertTrue(a-1e-6 <= target['time'] <= b+1e-6)
                self.assertLess(target['tcp_transform'][2][2],0.)
        self.assertIsNone(coordinator.step(frame(51)).packet)

    def test_pose_deviation_cancels_and_replans_on_the_current_frame(self):
        coordinator = self.coordinator(replace(PipelineConfig(), reachability_step=None))
        for i in range(51):
            result = coordinator.step(frame(i))
        old = result.packet['assignments'][0]
        changed = coordinator.step(frame(51,shift_object=old['object_id']))
        self.assertIsNotNone(changed.packet)
        self.assertTrue(any(item['task_id'] == old['task_id'] for item in changed.packet['cancelled_tasks']))
        self.assertTrue(any(event['event'] == 'POSE_DEVIATION' for event in changed.events))
        self.assertNotIn(old['task_id'],coordinator.plan)
        self.assertIn('INVALID_OR_REJECTED_PLAN',changed.reasons)

    def test_active_tasks_are_protected_and_robot_cooldown_is_retained(self):
        coordinator = self.coordinator()
        for i in range(56):
            coordinator.step(frame(i))
        self.assertEqual(len(coordinator.active),2)
        ids = set(coordinator.active)
        self.assertTrue(all(abs(time-6.1) < 1e-6 for time in coordinator.ready.values()))
        for i in range(56,76):
            result = coordinator.step(frame(i))
            if result.packet:
                self.assertFalse(ids&{item['task_id'] for item in result.packet['cancelled_tasks']})
        self.assertEqual(set(coordinator.active),ids)

    def test_task_start_and_grasp_time_can_be_separate(self):
        coordinator = self.coordinator(replace(PipelineConfig(),grasp_offset=.2))
        for i in range(51):
            result = coordinator.step(frame(i))
        self.assertAlmostEqual(result.packet['assignments'][0]['task_start_time'],1.1)
        self.assertAlmostEqual(result.packet['assignments'][0]['grasp_time'],1.3)
        for i in range(51,56):
            coordinator.step(frame(i))
        self.assertEqual(len(coordinator.active),2)
        self.assertFalse(coordinator.picked)
        for i in range(56,66):
            coordinator.step(frame(i))
        self.assertEqual(len(coordinator.picked),2)

    def test_failed_grasp_releases_robot_and_replans_without_success_cooldown(self):
        class Planner:
            def __init__(self):
                self.cancelled = []

            def observe(self, frame):
                pass

            def available(self, pair, now):
                return True

            def update(self, assignments, revision, now):
                return []

            def at_grasp(self, task, observed):
                if task.robot_id == 'right':
                    return True
                return None if observed.pose.time < task.grasp_time+.2-1e-6 else False

            def cancel(self, task_id):
                self.cancelled.append(task_id)

            def control(self, frame, active, result):
                pass

        cfg = replace(PipelineConfig(), prediction_horizon=2.6, grasp_offset=2.2,
                      planning_lead=.2, task_duration=3.6, post_task_wait=2.)
        planner = Planner()
        coordinator = AssignmentCoordinator({'left':WORKSPACE,'right':WORKSPACE},
            ['object_0','object_1'],50.,cfg,planner=planner)
        for i in range(180):
            coordinator.step(frame(i,2))
        failed = next(t for t in coordinator.history if t.robot_id == 'left')
        successful = next(t for t in coordinator.history if t.robot_id == 'right')
        self.assertAlmostEqual(failed.grasp_time,3.4)
        self.assertIn(failed.task_id,coordinator.active)
        self.assertAlmostEqual(coordinator.ready['left'],6.8)
        result = coordinator.step(frame(180,2))
        self.assertEqual(failed.status,'FAILED_IN_REPLAY')
        self.assertAlmostEqual(failed.finish_time,3.6)
        self.assertAlmostEqual(failed.reserved_until,3.6)
        self.assertAlmostEqual(coordinator.ready['left'],3.6)
        self.assertNotIn(failed.task_id,coordinator.active)
        self.assertIn(failed.task_id,planner.cancelled)
        self.assertIn('INVALID_OR_REJECTED_PLAN',result.reasons)
        retry = next(a for a in result.packet['assignments'] if a['object_id']==failed.object_id)
        self.assertEqual(retry['robot_id'],'left')
        self.assertAlmostEqual(retry['task_start_time'],3.8)
        self.assertTrue(successful.grasp_confirmed)
        self.assertAlmostEqual(coordinator.ready['right'],6.8)

    def test_static_priority_serializes_tasks_and_replans_after_completion(self):
        config = replace(PipelineConfig(), static_priority_order=('right', 'left'))
        coordinator = self.coordinator(config)
        grants, releases = [], []
        for i in range(500):
            result = coordinator.step(frame(i))
            self.assertLessEqual(len(coordinator.active), 1)
            self.assertLessEqual(len(coordinator.plan), 1)
            self.assertFalse(coordinator.active and coordinator.plan)
            grants.extend(e for e in result.events if e['event'] == 'STATIC_PRIORITY_GRANTED')
            releases.extend(e for e in result.events if e['event'] == 'STATIC_PRIORITY_RELEASED')
        self.assertGreaterEqual(len(grants), 2)
        self.assertEqual([e['robot_id'] for e in grants[:2]], ['right', 'left'])
        self.assertGreaterEqual(grants[1]['time'], releases[0]['time']+config.planning_lead-1e-6)
        self.assertEqual(releases[0]['status'], 'FINISHED_IN_REPLAY')

    def test_auto_static_priority_uses_every_scenario_robot(self):
        names = ('robot_c0_r0', 'robot_c0_r1', 'robot_c0_r2', 'robot_c1_r0',
                 'robot_c1_r1', 'robot_c2_r0', 'robot_c2_r1', 'robot_c2_r2')
        config = PipelineConfig.from_dict({'static_priority_order': 'auto'})
        self.assertEqual(config.resolve_static_priority_order(names), names)
        workspaces = {name: dict(WORKSPACE) for name in names}
        coordinator = AssignmentCoordinator(workspaces, ['object_0'], 50, config)
        self.assertEqual(coordinator.priority_order, names)
        explicit = PipelineConfig.from_dict({'static_priority_order': ['left', 'right']})
        with self.assertRaisesRegex(ValueError, 'must list every robot exactly once'):
            explicit.resolve_static_priority_order(names)

    def test_static_priority_releases_failed_attempt_to_next_arm(self):
        class Planner:
            def observe(self, frame): pass
            def available(self, pair, now): return True
            def update(self, assignments, revision, now): return []
            def at_grasp(self, task, observed): return False
            def cancel(self, task_id): pass
            def control(self, frame, active, result): pass

        config = replace(PipelineConfig(), static_priority_order=('left', 'right'),
                         grasp_offset=.2)
        coordinator = AssignmentCoordinator({'left':WORKSPACE,'right':WORKSPACE},
            ['object_0','object_1'],50.,config,planner=Planner())
        for i in range(150):
            coordinator.step(frame(i,2))
            self.assertLessEqual(len(coordinator.active), 1)
        first, second = coordinator.history[:2]
        self.assertEqual((first.robot_id, second.robot_id), ('left', 'right'))
        self.assertEqual(first.status, 'FAILED_IN_REPLAY')
        self.assertAlmostEqual(first.reserved_until, first.finish_time)
        self.assertGreaterEqual(second.start_time, first.finish_time+config.planning_lead-1e-6)

    def test_placement_owns_task_until_physical_completion(self):
        class Planner:
            requires_placement = True
            def observe(self, frame): pass
            def available(self, pair, now): return True
            def update(self, assignments, revision, now): return []
            def at_grasp(self, task, observed): return True
            def after_grasp(self, task, observed, now):
                return True if now >= task.grasp_time+.5-1e-6 else None
            def cancel(self, task_id): pass
            def control(self, frame, active, result): pass
        config = replace(PipelineConfig(), static_priority_order=('left','right'), grasp_offset=.2)
        coordinator = AssignmentCoordinator({'left':WORKSPACE,'right':WORKSPACE},
            ['object_0','object_1'],50.,config,planner=Planner())
        for i in range(66):
            coordinator.step(frame(i,2))
        task = next(iter(coordinator.active.values()))
        self.assertTrue(task.grasp_confirmed)
        self.assertFalse(task.placement_confirmed)
        self.assertNotIn(task.object_id, coordinator.picked)
        for i in range(66,91):
            coordinator.step(frame(i,2))
        self.assertTrue(task.placement_confirmed)
        self.assertIn(task.object_id, coordinator.picked)
        self.assertNotIn(task.task_id, coordinator.active)
        self.assertAlmostEqual(task.reserved_until, task.finish_time+config.post_task_wait)

    def test_future_input_changes_cannot_modify_an_already_issued_packet(self):
        a,b = self.coordinator(),self.coordinator()
        first_a = first_b = None
        for i in range(61):
            ra = a.step(frame(i))
            rb = b.step(frame(i,shift_object='object_0' if i > 50 else None))
            if i == 50:
                first_a,first_b = ra.packet,rb.packet
        self.assertEqual(json.dumps(first_a,sort_keys=True),json.dumps(first_b,sort_keys=True))

    def test_target_candidates_are_not_robot_waypoints_and_include_selected_time(self):
        times = np.linspace(0., 1., 11)
        poses = ObjectPoseSequence(0., 1., times, np.column_stack((.4+.01*times, np.zeros(11), np.full(11, .207))),
                                   np.tile([1., 0., 0., 0.], (11, 1)))
        task = Task('id','robot','object',.5,.5,3.5,5.5,TimeWindow(0.,1.))
        request = TargetGenerator(PipelineConfig()).for_task(task,poses,0.,'measured_wxyz')
        np.testing.assert_allclose([target['time'] for target in request['candidate_targets']],[.3,.5,.7])
        self.assertEqual(request['selected_target']['time'],.5)
        self.assertTrue(request['alternative_times_require_schedule_revalidation'])
        self.assertTrue(request['requires_ik_collision_and_trajectory_validation'])

    def test_downstream_planner_can_reject_an_unstarted_request(self):
        coordinator = self.coordinator()
        for i in range(51):
            result = coordinator.step(frame(i))
        rejected = result.packet['assignments'][0]['task_id']
        coordinator.reject_planned_task(rejected,'IK_REJECTED')
        result = coordinator.step(frame(51))
        self.assertTrue(any(item['task_id'] == rejected and item['reason'] == 'IK_REJECTED'
                            for item in result.packet['cancelled_tasks']))
        self.assertFalse(coordinator.history)
        self.assertTrue(all(time == 0. for time in coordinator.ready.values()))

    def test_tracking_gap_resets_model_and_invalidates_old_plan(self):
        coordinator = self.coordinator()
        for i in range(51):
            result = coordinator.step(frame(i))
        task_id = result.packet['assignments'][0]['task_id']
        result = coordinator.step(frame(52))  # missing the preceding 20ms frame
        self.assertTrue(any(item['task_id'] == task_id and item['reason'] == 'TRACK_GAP_RESET'
                            for item in result.packet['cancelled_tasks']))
        self.assertFalse(any(model.ready for model in coordinator.bank.models.values()))

    def test_due_task_checks_actual_position_before_marking_logical_grasp(self):
        coordinator = self.coordinator(replace(PipelineConfig(),position_deviation_threshold=10.))
        for i in range(51):
            result = coordinator.step(frame(i))
        chosen = result.packet['assignments'][0]
        for i in range(51,55):
            coordinator.step(frame(i))
        changed = frame(55)
        obj = chosen['object_id']
        changed.objects[obj] = ObjectObservation(Pose(1.1,[5.,0,.207],[1,0,0,0]),(0,0,0))
        result = coordinator.step(changed)
        self.assertNotIn(obj,coordinator.picked)
        self.assertTrue(any(item['task_id'] == chosen['task_id'] and item['reason'] == 'ACTUAL_POSITION_NOT_REACHABLE'
                            for item in result.packet['cancelled_tasks']))


if __name__ == '__main__':
    unittest.main()
