"""Regression checks against the original from-origin AR integrator."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import _bootstrap

from benchmarks.forecast_cache import legacy_predict
from dynamic_grasp_toolkit import ARConfig, Pose, create_predictor
from dynamic_grasp_toolkit.prediction.interface import PoseForecast
from dynamic_grasp_toolkit.prediction._core.online_ar_prediction import ARPrediction, OnlineARConfig
from dynamic_grasp_toolkit.prediction._core import online_ar_prediction as core


class ForecastCacheTests(unittest.TestCase):
    def kernel(self, order=2, horizon=1.):
        rng = np.random.default_rng(701+order)
        coefficients = rng.normal(0., .01, (6, order+1))
        coefficients[:, 0] += .65
        coefficients[:, 1] += .2
        return ARPrediction(7.03, horizon, (.3, -.4, .2),
            tuple(Rotation.from_euler('xyz', [.4, -.3, .2]).as_quat()[[3, 0, 1, 2]]),
            tuple(map(tuple, coefficients)), tuple(map(tuple, rng.normal(0., .4, (order, 6)))),
            OnlineARConfig(order=order), 0)

    def test_cached_nodes_and_fractional_queries_match_original_integrator(self):
        for order in [2, 4]:
            for horizon in [.03, .93, 1., 1.03]:
                with self.subTest(order=order, horizon=horizon):
                    kernel = self.kernel(order, horizon)
                    forecast = PoseForecast(kernel)
                    offsets = list(np.linspace(0., horizon, 32))
                    offsets += [time for time in [.1-1e-13, .1, .1+1e-13, .2, .9] if time <= horizon]
                    np.random.default_rng(79).shuffle(offsets)
                    for offset in offsets:
                        time = kernel.origin_time+float(offset)
                        expected, actual = legacy_predict(kernel, time), forecast.predict(time)
                        np.testing.assert_allclose(actual.position, expected.position, rtol=0., atol=1e-11)
                        self.assertLess((actual.rotation*expected.rotation.inv()).magnitude(), 1e-11)

    def test_ar_history_advances_once_and_shared_queries_do_not_recompute(self):
        forecast = PoseForecast(self.kernel())
        with patch.object(core.np, 'vstack', wraps=np.vstack) as advance:
            forecast.predict(forecast.origin_time+1.)
            self.assertEqual(advance.call_count, 10)
            for offset in [.1, .2, .8, .133333333333, .133333333333, .5, 0., 1.]:
                forecast.predict(forecast.origin_time+offset)
            self.assertEqual(advance.call_count, 10)
        with patch.object(type(forecast._kernel), 'predict', side_effect=AssertionError('cached query reran kernel')):
            forecast.predict(forecast.origin_time+.133333333333)

    def test_mutating_returned_pose_cannot_poison_cached_forecast(self):
        forecast = PoseForecast(self.kernel())
        time = forecast.origin_time+.3
        first = forecast.predict(time)
        position, quaternion = first.position.copy(), first.quaternion.copy()
        first.position[:] = 99.; first.quaternion[:] = 0.
        second = forecast.predict(time)
        np.testing.assert_array_equal(second.position, position)
        np.testing.assert_allclose(second.quaternion, quaternion, rtol=0., atol=1e-15)
        second.position[:] = -99.
        np.testing.assert_array_equal(forecast.predict(time).position, position)

    def test_invalid_query_does_not_build_or_extend_sequence(self):
        forecast = PoseForecast(self.kernel())
        for time in [np.nan, np.inf, forecast.origin_time-.01, forecast.origin_time+1.01]:
            with self.assertRaises(ValueError):
                forecast.predict(time)
        self.assertNotIn('_sequence', forecast._kernel.__dict__)
        self.assertFalse(forecast._pose_cache)

    def test_both_predictors_share_query_cache_and_old_snapshot_is_detached(self):
        for method in ['ar_rls_average', 'ar_rls_linear']:
            with self.subTest(method=method):
                model = create_predictor(method, config=ARConfig(rls_update_interval=None), warmup_duration=1.)
                def observation(index):
                    time = index/30.
                    return Pose(time, [.2+.1*time+.02*np.sin(time), .01*time*time, .2],
                        Rotation.from_euler('xyz', [.2*time, .1*np.sin(time), .3*time]).as_quat()[[3, 0, 1, 2]])
                for index in range(31):
                    model.update(observation(index))
                old = model.snapshot(1.)
                pose = old.predict(1.5)
                with patch.object(type(old._kernel), 'predict', side_effect=AssertionError('duplicate kernel query')):
                    old.predict(1.5)
                for index in range(31, 46):
                    model.update(observation(index))
                new = model.snapshot(1.)
                self.assertIsNot(old._pose_cache, new._pose_cache)
                np.testing.assert_array_equal(old.predict(1.5).position, pose.position)
                if method == 'ar_rls_average':
                    self.assertIsNot(old._kernel._sequence, new._kernel._sequence)


if __name__ == '__main__':
    unittest.main()
