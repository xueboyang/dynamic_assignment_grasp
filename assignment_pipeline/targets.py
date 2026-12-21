"""Sparse grasp-time targets, not robot control/interpolation trajectory points."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from dynamic_grasp_toolkit import GraspPosePredictor


def candidate_times(selected_time, window, interval, limit, now):
    first = math.ceil((max(window.start,now)-selected_time)/interval-1e-6)
    last = math.floor((window.end-selected_time)/interval+1e-6)
    if not first <= 0 <= last:
        raise ValueError('Selected grasp time is outside its current continuous reachable window')
    indices = sorted(range(first,last+1),key=lambda k:(abs(k),k))[:limit]
    return [selected_time+k*interval for k in sorted(indices)]


class TargetGenerator:
    def __init__(self, config):
        self.config = config
        self.generator = GraspPosePredictor(height_offset=config.grasp_height_offset,
            max_tilt=config.max_grasp_tilt,mode=config.grasp_mode)

    def for_task(self, task, object_poses, now, orientation_source):
        assignments, rejected = self.for_tasks([task], {task.object_id:object_poses}, now,
                                               {task.object_id:orientation_source})
        if rejected:
            raise ValueError(rejected[0]['reason'])
        return assignments[0]

    def for_tasks(self, tasks, object_sequences, now, orientation_sources):
        """Read saved object arrays, map all tasks together, then format output.

        There is no AR call or object-motion integration here. A rejected tilt
        cancels its entire task while valid tasks in the batch remain available.
        """
        tasks = list(tasks)
        order = {task.task_id:index for index, task in enumerate(tasks)}
        prepared, rejected = [], []
        for task in tasks:
            try:
                times = candidate_times(task.grasp_time, task.window, self.config.tcp_interval,
                                        self.config.max_tcp_candidates, now)
                sequence = object_sequences[task.object_id]
                positions, quaternions = sequence.arrays_at(times)
                prepared.append((task, sequence, times, positions, quaternions))
            except ValueError as exc:
                rejected.append(dict(task_id=task.task_id, reason=str(exc)))
        if not prepared:
            return [], rejected
        positions = np.concatenate([row[3] for row in prepared])
        quaternions = np.concatenate([row[4] for row in prepared])
        matrices, valid = self.generator.predict_transforms_batch(positions, quaternions, return_valid=True)
        accepted, cursor = [], 0
        for task, sequence, times, _, _ in prepared:
            stop = cursor+len(times)
            if np.all(valid[cursor:stop]):
                accepted.append((task, sequence, times, cursor, stop))
            else:
                rejected.append(dict(task_id=task.task_id, reason='No cube-aligned grasp face satisfies max_tilt'))
            cursor = stop
        if not accepted:
            return [], sorted(rejected, key=lambda row:order[row['task_id']])
        keep = np.concatenate([np.arange(start, stop) for _, _, _, start, stop in accepted])
        tcp_matrices = matrices[keep]
        tcp_rotations = Rotation.from_matrix(tcp_matrices[:, :3, :3])
        tcp_quaternions = tcp_rotations.as_quat()[:, [3, 0, 1, 2]]
        tcp_rpy = tcp_rotations.as_euler('xyz')
        assignments, output_cursor = [], 0
        for task, sequence, times, start, stop in accepted:
            targets = []
            for offset, time in enumerate(times):
                row, source_row = output_cursor+offset, start+offset
                targets.append(dict(time=float(time), selected=abs(time-task.grasp_time) < 1e-6,
                    object_position_m=positions[source_row].tolist(), object_quaternion_wxyz=quaternions[source_row].tolist(),
                    tcp_position_m=tcp_matrices[row, :3, 3].tolist(), tcp_quaternion_wxyz=tcp_quaternions[row].tolist(),
                    tcp_rpy_rad=tcp_rpy[row].tolist(), tcp_transform=tcp_matrices[row].tolist()))
            output_cursor += len(times)
            selected = next(target for target in targets if target['selected'])
            assignments.append(dict(task_id=task.task_id, robot_id=task.robot_id, object_id=task.object_id, status=task.status,
                task_start_time=task.start_time, grasp_time=task.grasp_time, task_finish_time=task.finish_time,
                robot_reserved_until=task.reserved_until, planning_required_before=task.start_time,
                reachable_grasp_window=[task.window.start, task.window.end],
                prediction_origin=sequence.origin_time, prediction_valid_until=sequence.origin_time+sequence.horizon,
                orientation_source=orientation_sources[task.object_id], grasp_mode=self.config.grasp_mode,
                selected_target=selected, candidate_targets=targets,
                alternative_times_require_schedule_revalidation=True, requires_ik_collision_and_trajectory_validation=True))
        return assignments, sorted(rejected, key=lambda row:order[row['task_id']])
