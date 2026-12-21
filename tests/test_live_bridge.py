import unittest
from types import SimpleNamespace
import numpy as np
import _bootstrap

from assignment_pipeline.live import ObservationSampler, CausalPredictionAudit
from assignment_pipeline.config import PipelineConfig
from assignment_pipeline.types import ObservationFrame, ObjectObservation
from dynamic_grasp_toolkit import Pose


class LiveBridgeTests(unittest.TestCase):
    def test_reads_current_state_only_at_requested_physics_stride(self):
        reads = []
        class Scene:
            objects = {'a':None,'b':None}
            world = SimpleNamespace(current_time=2.)
            def motion(self,time,name):
                reads.append((time,name))
                return Pose(time,[.4,0,.207],[1,0,0,0]),np.array([0,.06,0]),np.zeros(3)
        scene = Scene()
        sampler = ObservationSampler(1/120,4)
        self.assertIsNone(sampler.capture(scene,1,2.))
        self.assertEqual(reads,[])
        scene.world.current_time = 2.+4/120
        observed = sampler.capture(scene,4,2.)
        self.assertAlmostEqual(sampler.sample_hz,30.)
        self.assertEqual(observed.frame,1)
        self.assertAlmostEqual(observed.time,1/30)
        self.assertEqual(len(reads),2)
        self.assertTrue(all(time == scene.world.current_time for time,name in reads))
        self.assertTrue(all(obj.orientation_source == 'live_physx_wxyz' for obj in observed.objects.values()))

    def test_audit_scores_only_when_future_measurement_arrives(self):
        auditor = CausalPredictionAudit(10.)
        frame0 = ObservationFrame(0,0.,0.,{'a':ObjectObservation(Pose(0.,[.4,0,.2],[1,0,0,0]),(0,0,0))})
        auditor.register(frame0,{'a':[Pose(0.,[.4,0,.2],[1,0,0,0]),Pose(.1,[.4,0,.2],[1,0,0,0])]})
        self.assertEqual(auditor.describe()['scored_predictions'],0)
        auditor.receive_current(frame0)
        self.assertEqual(auditor.describe()['scored_predictions'],0)
        frame1 = ObservationFrame(1,.1,.1,{'a':ObjectObservation(Pose(.1,[.401,0,.2],[1,0,0,0]),(0,0,0))})
        auditor.receive_current(frame1)
        self.assertEqual(auditor.describe()['scored_predictions'],1)
        self.assertAlmostEqual(auditor.describe()['position_rmse_mm'],1.)
        self.assertNotIn('_pose',auditor.rows[0])

    def test_large_clock_mismatch_is_not_silently_normalized(self):
        scene = SimpleNamespace(world=SimpleNamespace(current_time=3.),objects={})
        with self.assertRaises(ValueError):
            ObservationSampler(1/120,4).capture(scene,4,0.)

    def test_ten_hz_average_ar_is_valid_but_linear_derivative_window_needs_more_samples(self):
        PipelineConfig().validate_sampling(10.)
        with self.assertRaises(ValueError):
            PipelineConfig(predictor='ar_rls_linear').validate_sampling(10.)


if __name__ == '__main__':
    unittest.main()
