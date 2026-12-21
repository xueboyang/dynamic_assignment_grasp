"""Batch mapping must preserve scalar geometry, time candidates and failures."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import _bootstrap

from assignment_pipeline import PipelineConfig
from assignment_pipeline.targets import TargetGenerator
from assignment_pipeline.types import ObjectPoseSequence, Task, TimeWindow
from dynamic_grasp_toolkit import GraspPosePredictor, Pose
from dynamic_grasp_toolkit.grasp.geometry import cube_rotational_symmetries
from benchmarks.tcp_reference import scalar_request
from benchmarks.forecast_cache import approximately_equal


class BatchedGraspTests(unittest.TestCase):
    def sequence(self, tilt=0.):
        times = np.linspace(0., 1., 11)
        quaternions = Rotation.from_euler('xyz', np.column_stack((
            np.full(11, tilt), .03*times, .2*times))).as_quat()[:, [3, 0, 1, 2]]
        return ObjectPoseSequence(0., 1., times, np.column_stack((.4+.01*times, .02*times, np.full(11, .207))), quaternions)

    def task(self, name='a', robot='r', selected=.5):
        return Task(name, robot, name, selected, selected, selected+3., selected+5., TimeWindow(0., 1.))

    def test_batch_matches_scalar_for_random_and_tied_orientations(self):
        random = Rotation.random(200, random_state=49).as_quat()
        special = Rotation.from_euler('xyz', [[0, 0, 0], [np.pi, 0, 0], [0, np.pi, 0], [0, 0, np.pi],
            [np.pi/4, 0, 0], [0, np.pi/4, 0], [0, 0, np.pi/4], [np.pi/4+1e-11, 0, np.pi/4],
            [np.pi/4-1e-11, 0, np.pi/4]]).as_quat()
        q = np.vstack((random, special))[:, [3, 0, 1, 2]]
        q[:10] *= 1e200  # Preserve scalar normalization behavior for large inputs.
        p = np.random.default_rng(16).normal(size=(len(q), 3))
        for mode in ['4dof', '6dof']:
            with self.subTest(mode=mode):
                generator = GraspPosePredictor(mode=mode)
                expected = np.array([generator.predict_transform(position, quat) for position, quat in zip(p, q)])
                actual = generator.predict_transforms_batch(p, q)
                np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-11)
                self.assertTrue(np.all(actual[:, 2, 2] <= 1e-12))

    def test_batch_is_invariant_to_cube_axis_labels(self):
        object_axes = Rotation.from_euler('xyz', [.33, -.47, .19]).as_matrix()
        relabelled = object_axes @ cube_rotational_symmetries()
        q = Rotation.from_matrix(relabelled).as_quat()[:, [3, 0, 1, 2]]
        matrices = GraspPosePredictor().predict_transforms_batch(np.zeros((24, 3)), q)
        np.testing.assert_allclose(matrices, np.broadcast_to(matrices[0], matrices.shape), rtol=0., atol=1e-11)

    def test_empty_invalid_and_tilt_batch_contract(self):
        generator = GraspPosePredictor(max_tilt=.1)
        self.assertEqual(generator.predict_transforms_batch(np.empty((0, 3)), np.empty((0, 4))).shape, (0, 4, 4))
        q = Rotation.from_euler('x', [[0.], [.4]]).as_quat()[:, [3, 0, 1, 2]]
        _, valid = generator.predict_transforms_batch(np.zeros((2, 3)), q, return_valid=True)
        np.testing.assert_array_equal(valid, [True, False])
        with self.assertRaises(ValueError):
            generator.predict_transforms_batch(np.zeros((2, 3)), q)
        with self.assertRaises(ValueError):
            generator.predict_transforms_batch(np.zeros((1, 3)), np.zeros((1, 4)))

    def test_all_output_fields_and_candidate_times_match_scalar_reference(self):
        tasks = [self.task('a', 'r0', .1), self.task('b', 'r1', .5), self.task('c', 'r2', .9)]
        sequences = {t.object_id:self.sequence(.1) for t in tasks}
        sources = {t.object_id:'measured_wxyz' for t in tasks}
        for mode in ['4dof', '6dof']:
            generator = TargetGenerator(replace(PipelineConfig(), grasp_mode=mode))
            expected = [scalar_request(generator, t, sequences[t.object_id], 0., sources[t.object_id]) for t in tasks]
            actual, rejected = generator.for_tasks(tasks, sequences, 0., sources)
            self.assertFalse(rejected)
            self.assertTrue(approximately_equal(actual, expected))

    def test_target_generation_does_not_create_Pose_or_use_scalar_geometry(self):
        sequence, task = self.sequence(), self.task()
        generator = TargetGenerator(PipelineConfig())
        with patch.object(Pose, '__post_init__', side_effect=AssertionError('new Pose in TCP mapping')), patch.object(
                ObjectPoseSequence, 'pose_at', side_effect=AssertionError('scalar pose lookup')), patch.object(
                GraspPosePredictor, 'predict_pose', side_effect=AssertionError('scalar geometry')):
            request = generator.for_task(task, sequence, 0., 'measured_wxyz')
        self.assertEqual(len(request['candidate_targets']), 3)

    def test_rejected_task_does_not_discard_valid_task(self):
        generator = TargetGenerator(replace(PipelineConfig(), max_grasp_tilt=.1))
        tasks = [self.task('good', 'r0'), self.task('bad', 'r1'), self.task('after', 'r2')]
        bad = self.sequence()
        quaternions = bad.quaternions.copy()
        quaternions[7] = Rotation.from_euler('x', .4).as_quat()[[3, 0, 1, 2]]
        bad = ObjectPoseSequence(0., 1., bad.times, bad.positions, quaternions)
        after = self.sequence()
        after = ObjectPoseSequence(0., 1., after.times, after.positions+[.2, .1, 0.], after.quaternions)
        sequences = {'good':self.sequence(), 'bad':bad, 'after':after}
        actual, rejected = generator.for_tasks(tasks, sequences, 0., {t.object_id:'measured' for t in tasks})
        self.assertEqual([t['task_id'] for t in actual], ['good', 'after'])
        self.assertEqual([t['task_id'] for t in rejected], ['bad'])
        self.assertTrue(approximately_equal(actual[1], scalar_request(generator, tasks[2], after, 0., 'measured')))
        with self.assertRaisesRegex(ValueError, 'max_tilt'):
            generator.for_task(tasks[1], sequences['bad'], 0., 'measured')

    def test_mixed_failure_reasons_keep_original_task_order(self):
        generator = TargetGenerator(replace(PipelineConfig(), max_grasp_tilt=.1))
        tasks = [self.task('tilt', 'r0'), self.task('unknown_time', 'r1', .55), self.task('good', 'r2')]
        sequences = {'tilt':self.sequence(.4), 'unknown_time':self.sequence(), 'good':self.sequence()}
        assignments, rejected = generator.for_tasks(tasks, sequences, 0., {t.object_id:'measured' for t in tasks})
        self.assertEqual([row['task_id'] for row in rejected], ['tilt', 'unknown_time'])
        self.assertEqual([row['task_id'] for row in assignments], ['good'])

    def test_one_time_candidate_is_supported_without_changing_geometry(self):
        task, sequence = self.task(), self.sequence()
        generator = TargetGenerator(replace(PipelineConfig(), max_tcp_candidates=1))
        request = generator.for_task(task, sequence, 0., 'measured')
        self.assertEqual(len(request['candidate_targets']), 1)
        self.assertEqual(request['selected_target']['time'], .5)
        self.assertTrue(approximately_equal(request, scalar_request(generator, task, sequence, 0., 'measured')))


if __name__ == '__main__':
    unittest.main()
