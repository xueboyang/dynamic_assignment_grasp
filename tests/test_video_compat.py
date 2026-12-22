import unittest
from pathlib import Path

import numpy as np

from conveyor_scene.video import SimulationVideo


class _World:
    current_time = 0.0


class _Orchestrator:
    def __init__(self):
        self.calls = []

    def step(self, **kwargs):
        self.calls.append(kwargs)


class _Annotator:
    def __init__(self):
        self.detach_targets = []

    def get_data(self):
        return np.zeros((144, 256, 4), dtype=np.uint8)

    def detach(self, targets):
        self.detach_targets.append(targets)


class _Image:
    @staticmethod
    def fromarray(frame):
        return _SavedImage(frame)


class _SavedImage:
    def __init__(self, frame):
        self.frame = frame
        self.path = None

    def save(self, path):
        self.path = path


class _Product:
    path = '/Render/Test/Recording'

    def __init__(self):
        self.destroyed = 0

    def destroy(self):
        self.destroyed += 1


class VideoCompatibilityTest(unittest.TestCase):
    def test_capture_uses_api_compatible_synchronous_step(self):
        video = SimulationVideo.__new__(SimulationVideo)
        video.rep = type('Replicator', (), {'orchestrator': _Orchestrator()})()
        video.rgb = _Annotator()
        video.image = _Image
        video.frame_dir = Path('frames')
        video.captures = 0
        video.capture(_World())

        self.assertEqual(video.rep.orchestrator.calls, [dict(
            rt_subframes=2, delta_time=0.0, pause_timeline=False)])
        self.assertNotIn('wait_for_render', video.rep.orchestrator.calls[0])
        self.assertEqual(video.captures, 1)

    def test_close_detaches_by_path_string_and_is_idempotent(self):
        video = SimulationVideo.__new__(SimulationVideo)
        annotator, product = _Annotator(), _Product()
        video.rgb = annotator
        video.product = product
        video.product_path = product.path
        video.close_errors = []

        video.close()
        video.close()

        self.assertEqual(annotator.detach_targets, [[product.path]])
        self.assertEqual(product.destroyed, 1)
        self.assertEqual(video.close_errors, [])

    def test_close_preserves_primary_exception_and_records_cleanup_failure(self):
        video = SimulationVideo.__new__(SimulationVideo)

        class FailingAnnotator(_Annotator):
            def detach(self, targets):
                raise AttributeError("'HydraTexture' object has no attribute 'split'")

        product = _Product()
        video.rgb = FailingAnnotator()
        video.product = product
        video.product_path = product.path
        video.close_errors = []

        video.close()

        self.assertEqual(product.destroyed, 1)
        self.assertEqual(len(video.close_errors), 1)
        self.assertIn('annotator detach:', video.close_errors[0])


if __name__ == '__main__':
    unittest.main()
