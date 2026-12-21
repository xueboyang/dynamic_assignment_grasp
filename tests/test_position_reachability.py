"""Position-only geometry must not integrate orientation or create full poses."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import _bootstrap

import test_forecast_cache as cache_tests
from benchmarks.forecast_cache import legacy_predict
from assignment_pipeline import AssignmentCoordinator, PipelineConfig
from assignment_pipeline.reachability import predict_windows
from assignment_pipeline.types import PredictionSamples, ObservationFrame, ObjectObservation
from assignment_pipeline.live import CausalPredictionAudit
from dynamic_grasp_toolkit import Pose
from dynamic_grasp_toolkit.prediction.interface import PoseForecast
from dynamic_grasp_toolkit.prediction._core import online_ar_prediction as average_core
from dynamic_grasp_toolkit.prediction._core import ar_derivative_prediction as linear_core


class PositionReachabilityTests(unittest.TestCase):
    def test_average_batch_matches_old_pose_positions_without_any_rotation(self):
        fixture = cache_tests.ForecastCacheTests()
        for order in [2, 4]:
            for horizon in [.03, .93, 1., 1.03]:
                with self.subTest(order=order, horizon=horizon):
                    kernel = fixture.kernel(order, horizon)
                    forecast = PoseForecast(kernel)
                    times = kernel.origin_time+np.linspace(0., horizon, 32)[::-1]
                    expected = np.array([legacy_predict(kernel, float(t)).position for t in times])
                    with patch.object(average_core, 'Rotation') as rotations, patch.object(
                            PoseForecast, 'predict', side_effect=AssertionError('full pose requested')):
                        actual = forecast.predict_positions(times)
                        self.assertEqual(rotations.mock_calls, [])
                    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-11)
                    self.assertNotIn('_rotation_cache', kernel.__dict__)
                    actual[:] = 99.
                    np.testing.assert_allclose(forecast.predict_positions(times), expected, rtol=0., atol=1e-11)
                    # A later grasp request still sees the original full orientation.
                    pose = forecast.predict(float(times[0]))
                    self.assertLess((pose.rotation*legacy_predict(kernel, float(times[0])).rotation.inv()).magnitude(), 1e-11)

    def test_linear_batch_matches_segment_math_without_rotation_initialization(self):
        pose = Pose(2., [.3, -.2, .4], [1., 0., 0., 0.])
        rate = np.array([.1, .2, -.03, .2, -.1, .3])
        acceleration = np.array([.02, -.04, .03, .1, .2, -.1])
        nodes = np.random.default_rng(13).normal(0., .2, (10, 6))
        for quantity in ['velocity', 'acceleration']:
            for hold in ['zoh', 'linear']:
                with self.subTest(quantity=quantity, hold=hold):
                    with patch.object(linear_core, 'Rotation') as rotations:
                        kernel = linear_core.DerivativeForecast(pose, rate, acceleration, nodes, quantity, hold)
                        times = 2.+np.linspace(0., 1., 31)
                        points = kernel.predict_positions(times)
                        expected = np.array([kernel._state(float(t)-2.)[0] for t in times])
                        self.assertEqual(rotations.mock_calls, [])
                    np.testing.assert_allclose(points, expected, rtol=0., atol=1e-12)
                    self.assertEqual(kernel._rotations, [])
                    self.assertNotIn('initial_rotation', kernel.__dict__)

    def test_custom_position_only_forecasts_remain_compatible(self):
        class Forecast:
            origin_time, horizon = 0., 1.
            def predict_positions(self, times):
                return np.column_stack((np.abs(times-.5), np.zeros(len(times)), np.full(len(times), .2)))
            def predict(self, time):
                raise AssertionError('Geometry asked for orientation')
        workspace = dict(target_region=[[.3, -1., .1], [.5, 1., .3]],
                         object_center_sphere_center=[0., 0., 0.], radius=3.)
        windows, samples = predict_windows({'a':Forecast()}, {'robot':workspace}, 30., 15.)
        self.assertEqual(len(windows['a', 'robot']), 2)
        self.assertEqual(len(samples['a']), 31)
        with self.assertRaises(ValueError):
            samples['a'].positions[0, 0] = 9.
        auditor = CausalPredictionAudit(30., include_orientation=False)
        auditor.register(ObservationFrame(0, 0., 0., {}), samples)
        actual = ObservationFrame(3, .1, .1, {'a':ObjectObservation(Pose(.1, [.4, 0., .2], [1., 0., 0., 0.]), (0., 0., 0.))})
        auditor.receive_current(actual)
        self.assertAlmostEqual(auditor.describe()['position_rmse_mm'], 0.)
        self.assertIsNone(auditor.describe()['orientation_rmse_deg'])

    def test_busy_robot_still_gets_complete_poses_from_the_AR_stage(self):
        workspace = dict(target_region=[[.1, -1., .1], [1.5, 1., .5]],
                         object_center_sphere_center=[.5, 0., .2], radius=3.)
        coordinator = AssignmentCoordinator({'r':workspace}, ['a'], 30.)
        coordinator.ready['r'] = 20.
        with patch.object(PoseForecast, 'predict', side_effect=AssertionError('Unexpected pose query')):
            for i in range(31):
                t = i/30.
                result = coordinator.step(ObservationFrame(i, t, t, {
                    'a':ObjectObservation(Pose(t, [.4+.05*t, 0., .2], [1., 0., 0., 0.]), (.05, 0., 0.))}))
        self.assertIsNone(result.packet)
        self.assertEqual(len(result.predictions['a']), 11)
        self.assertEqual(coordinator.bank.forecasts['a'].quaternions.shape, (11, 4))
        self.assertFalse(hasattr(coordinator.bank.forecasts['a'], '_kernel'))

    def test_optional_orientation_audit_remains_available(self):
        class Forecast:
            def predict(self, time):
                return Pose(time, [.4, 0., .2], [1., 0., 0., 0.])
        samples = PredictionSamples([.1], [[.4, 0., .2]], Forecast())
        audit = CausalPredictionAudit(10., include_orientation=True)
        audit.register(ObservationFrame(0, 0., 0., {}), {'a':samples})
        observed = Pose(.1, [.4, 0., .2], Rotation.from_rotvec([0., 0., .1]).as_quat()[[3, 0, 1, 2]])
        audit.receive_current(ObservationFrame(1, .1, .1, {'a':ObjectObservation(observed, (0., 0., 0.))}))
        self.assertEqual(audit.describe()['orientation_scored_predictions'], 1)
        self.assertAlmostEqual(audit.describe()['orientation_rmse_deg'], np.rad2deg(.1))

    def test_bad_batch_times_are_rejected_without_generating_orientation(self):
        forecast = PoseForecast(cache_tests.ForecastCacheTests().kernel())
        for times in [[np.nan], [0.], [99.], [[7.1, 7.2]]]:
            with self.assertRaises(ValueError):
                forecast.predict_positions(times)
        self.assertEqual(forecast.predict_positions([]).shape, (0, 3))
        self.assertNotIn('_rotation_cache', forecast._kernel.__dict__)

    def test_orientation_deviation_still_cancels_a_not_started_task(self):
        workspace = dict(target_region=[[.1, -1., .1], [1.5, 1., .5]],
                         object_center_sphere_center=[.5, 0., .2], radius=3.)
        coordinator = AssignmentCoordinator({'r':workspace}, ['a'], 30.)
        for i in range(31):
            t = i/30.
            coordinator.step(ObservationFrame(i, t, t, {
                'a':ObjectObservation(Pose(t, [.4, 0., .2], [1., 0., 0., 0.]), (0., 0., 0.))}))
        task_id = next(iter(coordinator.plan))
        quaternion = Rotation.from_rotvec([0., 0., .4]).as_quat()[[3, 0, 1, 2]]
        for index in [31, 32, 33]:
            t = index/30.
            result = coordinator.step(ObservationFrame(index, t, t, {
                'a':ObjectObservation(Pose(t, [.4, 0., .2], quaternion), (0., 0., 0.))}))
            if index < 33:
                self.assertFalse(any(e['event'] == 'POSE_DEVIATION' for e in result.events))
        self.assertTrue(any(e['event'] == 'POSE_DEVIATION' for e in result.events))
        self.assertTrue(any(c['task_id'] == task_id and c['reason'] == 'POSE_DEVIATION'
                            for c in result.packet['cancelled_tasks']))

    def test_off_phase_refresh_with_nonzero_offset_only_uses_saved_grasp_times(self):
        workspace = dict(target_region=[[.1, -1., .1], [1.5, 1., .5]],
                         object_center_sphere_center=[.5, 0., .2], radius=3.)
        config = replace(PipelineConfig(), grasp_offset=1/30.)
        coordinator = AssignmentCoordinator({'r':workspace}, ['a'], 30., config)
        for index in range(32):
            t = index/30.
            if index == 31:
                coordinator.reject_planned_task(next(iter(coordinator.plan)))
            result = coordinator.step(ObservationFrame(index, t, t, {
                'a':ObjectObservation(Pose(t, [.4, 0., .2], [1., 0., 0., 0.]), (0., 0., 0.))}))
        sequence = result.predictions['a']
        self.assertEqual(len(sequence), 11)
        self.assertAlmostEqual(sequence.times[0], t)
        request = result.packet['assignments'][0]
        self.assertAlmostEqual(request['task_start_time']*30, round(request['task_start_time']*30))
        self.assertTrue(all(sequence.has_time(target['time']) for target in request['candidate_targets']))


if __name__ == '__main__':
    unittest.main()
