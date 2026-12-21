"""Scalar pre-batch target generator, retained for numerical regression only."""
import numpy as np
from assignment_pipeline.targets import candidate_times


def scalar_request(generator, task, object_poses, now, orientation_source):
    times = candidate_times(task.grasp_time, task.window, generator.config.tcp_interval,
                            generator.config.max_tcp_candidates, now)
    targets = []
    for time in times:
        object_pose = object_poses.pose_at(time)
        tcp = generator.generator.predict_pose(object_pose)
        matrix = np.eye(4); matrix[:3, :3] = tcp.rotation.as_matrix(); matrix[:3, 3] = tcp.position
        targets.append(dict(time=float(time), selected=abs(time-task.grasp_time) < 1e-6,
            object_position_m=object_pose.position.tolist(), object_quaternion_wxyz=object_pose.quaternion.tolist(),
            tcp_position_m=tcp.position.tolist(), tcp_quaternion_wxyz=tcp.quaternion.tolist(),
            tcp_rpy_rad=tcp.rotation.as_euler('xyz').tolist(), tcp_transform=matrix.tolist()))
    return dict(task_id=task.task_id, robot_id=task.robot_id, object_id=task.object_id, status=task.status,
        task_start_time=task.start_time, grasp_time=task.grasp_time, task_finish_time=task.finish_time,
        robot_reserved_until=task.reserved_until, planning_required_before=task.start_time,
        reachable_grasp_window=[task.window.start, task.window.end],
        prediction_origin=object_poses.origin_time, prediction_valid_until=object_poses.origin_time+object_poses.horizon,
        orientation_source=orientation_source, grasp_mode=generator.config.grasp_mode,
        selected_target=next(target for target in targets if target['selected']), candidate_targets=targets,
        alternative_times_require_schedule_revalidation=True, requires_ik_collision_and_trajectory_validation=True)
