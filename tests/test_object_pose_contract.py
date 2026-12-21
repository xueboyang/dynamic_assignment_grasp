"""AR finishes object poses; geometry and TCP generation can only read them."""
from dataclasses import replace, FrozenInstanceError
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import _bootstrap
import test_forecast_cache as cache_tests

from benchmarks.forecast_cache import legacy_predict
from assignment_pipeline import PipelineConfig
from assignment_pipeline.prediction import PredictionBank
from assignment_pipeline.reachability import predict_windows
from assignment_pipeline.targets import TargetGenerator, candidate_times
from assignment_pipeline.types import ObjectPoseSequence, ObservationFrame, ObjectObservation, Task, TimeWindow, StepResult
from assignment_pipeline.live import CausalPredictionAudit
from assignment_pipeline.export import ResultRecorder
from dynamic_grasp_toolkit import Pose
from dynamic_grasp_toolkit.prediction.interface import PoseForecast
from dynamic_grasp_toolkit.prediction._core.ar_derivative_prediction import DerivativeForecast


class CompleteObjectPoseTests(unittest.TestCase):
    def observation(self, index):
        t = index/30.
        quaternion = Rotation.from_rotvec(np.array([.1, .2, .3])*t).as_quat()[[3, 0, 1, 2]]
        return ObservationFrame(index, t, t, {'a':ObjectObservation(Pose(t, [.4+.1*t, 0., .2], quaternion), (.1, 0., 0.))})

    def ready_bank(self, config=None):
        bank = PredictionBank(config or PipelineConfig(), 30.)
        for index in range(31):
            bank.update(self.observation(index))
        return bank

    def test_average_full_batch_matches_original_positions_and_orientations(self):
        for order in [2, 4]:
            for horizon in [.03, .93, 1., 1.03]:
                with self.subTest(order=order, horizon=horizon):
                    kernel = cache_tests.ForecastCacheTests().kernel(order, horizon)
                    times = kernel.origin_time+np.linspace(0., horizon, 32)[::-1]
                    expected = [legacy_predict(kernel, float(t)) for t in times]
                    with patch.object(PoseForecast, 'predict', side_effect=AssertionError('scalar full-pose query')):
                        p, q = PoseForecast(kernel).predict_pose_arrays(times)
                    np.testing.assert_allclose(p, [pose.position for pose in expected], rtol=0., atol=1e-11)
                    errors = Rotation.from_quat(q[:, [1, 2, 3, 0]])*Rotation.from_quat(
                        np.array([pose.quaternion for pose in expected])[:, [1, 2, 3, 0]]).inv()
                    self.assertLess(float(np.max(errors.magnitude())), 1e-11)

    def test_linear_full_batch_preserves_original_rotation_integration(self):
        initial = Pose(2., [.3, -.2, .4], Rotation.from_euler('xyz', [.3, -.2, .1]).as_quat()[[3, 0, 1, 2]])
        rate = np.array([.1, .2, -.03, .2, -.1, .3])
        acceleration = np.array([.02, -.04, .03, .1, .2, -.1])
        nodes = np.random.default_rng(13).normal(0., .2, (10, 6))
        for quantity in ['velocity', 'acceleration']:
            for hold in ['zoh', 'linear']:
                with self.subTest(quantity=quantity, hold=hold):
                    reference = DerivativeForecast(initial, rate, acceleration, nodes, quantity, hold)
                    actual = DerivativeForecast(initial, rate, acceleration, nodes, quantity, hold)
                    times = 2.+np.linspace(0., 1., 31)
                    expected = [reference.predict(float(t)) for t in times]
                    p, q = actual.predict_pose_arrays(times)
                    np.testing.assert_allclose(p, [pose.position for pose in expected], rtol=0., atol=1e-12)
                    errors = Rotation.from_quat(q[:, [1, 2, 3, 0]])*Rotation.from_quat(
                        np.array([pose.quaternion for pose in expected])[:, [1, 2, 3, 0]]).inv()
                    self.assertLess(float(np.max(errors.magnitude())), 1e-11)

    def test_AR_output_is_complete_before_any_downstream_stage(self):
        for predictor in ['ar_rls_average', 'ar_rls_linear']:
            with self.subTest(predictor=predictor):
                bank = self.ready_bank(replace(PipelineConfig(), predictor=predictor))
                sequence = bank.snapshot(['a'], 1.)['a']
                self.assertIsInstance(sequence, ObjectPoseSequence)
                self.assertEqual(sequence.positions.shape, (11, 3))
                self.assertEqual(sequence.quaternions.shape, (11, 4))
                np.testing.assert_allclose(sequence.times, 1.+np.arange(11)*.1)
                self.assertGreater(np.linalg.norm(sequence.quaternions[-1]-sequence.quaternions[0]), .01)
                self.assertFalse(hasattr(sequence, '_kernel'))

    def test_all_downstream_consumers_work_with_motion_predictor_disabled(self):
        bank = self.ready_bank()
        sequence = bank.snapshot(['a'], 1.)['a']
        workspace = dict(target_region=[[.1, -1., .1], [1.5, 1., .5]],
                         object_center_sphere_center=[.5, 0., .2], radius=3.)
        task = Task('id', 'r', 'a', 1.1, 1.1, 4.1, 6.1, TimeWindow(1., 2.))
        with patch.object(PoseForecast, 'predict', side_effect=AssertionError('downstream called AR')), patch.object(
                PoseForecast, 'predict_pose_arrays', side_effect=AssertionError('downstream integrated object poses')):
            windows, samples = predict_windows({'a':sequence}, {'r':workspace}, 30., 15., use_saved_grid=True)
            request = TargetGenerator(PipelineConfig()).for_task(task, sequence, 1., 'measured_wxyz')
            self.assertEqual(request['selected_target']['time'], 1.1)
            self.assertTrue(windows)
            self.assertIs(samples['a'], sequence)
            audit = CausalPredictionAudit(30., include_orientation=True)
            audit.register(self.observation(30), samples)
            audit.receive_current(self.observation(33))
            self.assertEqual(audit.describe()['orientation_scored_predictions'], 1)
            bank.deviations(self.observation(33), ['a'])
            result = StepResult(1., predictions=samples)
            recorder = ResultRecorder(include_predictions=True)
            recorder.consume(result, 0.)
            self.assertEqual(len(recorder.predictions), 11)

    def test_non_grid_TCP_candidates_are_precomputed_in_AR_stage(self):
        config = replace(PipelineConfig(), reachability_step=None, tcp_interval=.07, max_tcp_candidates=3)
        bank = self.ready_bank(config)
        raw = bank.models['a'].snapshot(1.)
        sequence = bank.snapshot(['a'], 1.)['a']
        for selected in np.arange(30, 61)/30.:
            for time in candidate_times(float(selected), TimeWindow(1., 2.), .07, 3, 1.):
                expected, actual = raw.predict(time), sequence.pose_at(time)
                np.testing.assert_allclose(actual.position, expected.position, rtol=0., atol=1e-11)
                self.assertLess((actual.rotation*expected.rotation.inv()).magnitude(), 1e-11)

    def test_unprepared_time_raises_instead_of_extrapolating(self):
        sequence = self.ready_bank().snapshot(['a'], 1.)['a']
        with self.assertRaisesRegex(ValueError, 'not prepared'):
            sequence.pose_at(1.015)
        with self.assertRaisesRegex(ValueError, 'not prepared'):
            sequence.predict_positions([1.015])

    def test_saved_pose_arrays_and_old_snapshots_are_isolated(self):
        bank = self.ready_bank()
        old = bank.snapshot(['a'], 1.)['a']
        old_p, old_q = old.positions.copy(), old.quaternions.copy()
        with self.assertRaises(ValueError):
            old.quaternions[0, 0] = 0.
        with self.assertRaises(FrozenInstanceError):
            old.horizon = 5.
        pose = old.pose_at(1.5); pose.position[:] = 99.; pose.quaternion[:] = 0.
        for index in range(31, 46):
            bank.update(self.observation(index))
        new = bank.snapshot(['a'], 1.5)['a']
        self.assertIsNot(old, new)
        np.testing.assert_array_equal(old.positions, old_p)
        np.testing.assert_array_equal(old.quaternions, old_q)


if __name__ == '__main__':
    unittest.main()
