import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from conveyor_scene.video import HEIGHT, SimulationVideo, WIDTH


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
        return np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8)

    def detach(self, targets):
        self.detach_targets.append(targets)


class _Process:
    def __init__(self, returncode=0):
        self.stdin = io.BytesIO()
        self.stderr = io.BytesIO(b'')
        self.returncode = returncode

    def wait(self):
        return self.returncode


class _Product:
    path = '/Render/Test/Recording'

    def __init__(self):
        self.destroyed = 0

    def destroy(self):
        self.destroyed += 1


class VideoCompatibilityTest(unittest.TestCase):
    def test_capture_streams_raw_frame_without_image_writer(self):
        video = SimulationVideo.__new__(SimulationVideo)
        video.rep = type('Replicator', (), {'orchestrator': _Orchestrator()})()
        video.rgb = _Annotator()
        video.encoder = 'ffmpeg'
        video.process = _Process()
        video.fps = 30
        video.partial = Path('simulation.partial.mp4')
        video.captures = 0
        video.capture(_World())

        self.assertEqual(video.rep.orchestrator.calls, [dict(
            rt_subframes=2, delta_time=0.0, pause_timeline=False)])
        self.assertNotIn('wait_for_render', video.rep.orchestrator.calls[0])
        self.assertEqual(len(video.process.stdin.getvalue()), WIDTH * HEIGHT * 3)
        self.assertEqual(video.captures, 1)
        self.assertFalse(hasattr(video, 'frame_dir'))

    def test_finish_promotes_only_the_completed_mp4(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'simulation.mp4'
            partial = Path(directory) / 'simulation.partial.mp4'
            partial.write_bytes(b'encoded video')
            video = SimulationVideo.__new__(SimulationVideo)
            video.rgb = None
            video.product = None
            video.product_path = None
            video.close_errors = []
            video.captures = 3
            video.fps = 30
            video.output = output
            video.partial = partial
            video.encoder = 'ffmpeg'
            video.process = _Process()
            video.encode_result = None

            result = video.finish()

            self.assertEqual(result['file'], 'simulation.mp4')
            self.assertEqual(result['frames'], 3)
            self.assertEqual(output.read_bytes(), b'encoded video')
            self.assertFalse(partial.exists())
            self.assertEqual(list(Path(directory).iterdir()), [output])

    def test_close_detaches_by_path_string_and_is_idempotent(self):
        video = SimulationVideo.__new__(SimulationVideo)
        annotator, product = _Annotator(), _Product()
        video.rgb = annotator
        video.product = product
        video.product_path = product.path
        video.close_errors = []
        video.encoder = None
        video.process = None
        video.captures = 0
        video.encode_result = dict(file=None, fps=30, frames=0, requested_frames=0,
                                   error='MP4 encoding requires FFmpeg or imageio-ffmpeg')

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
        video.encoder = None
        video.process = None
        video.captures = 0
        video.encode_result = dict(file=None, fps=30, frames=0, requested_frames=0,
                                   error='MP4 encoding requires FFmpeg or imageio-ffmpeg')

        video.close()

        self.assertEqual(product.destroyed, 1)
        self.assertEqual(len(video.close_errors), 1)
        self.assertIn('annotator detach:', video.close_errors[0])


if __name__ == '__main__':
    unittest.main()
