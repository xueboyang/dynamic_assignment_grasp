"""Read current observations only; frame-grid clock removes recorded float jitter."""
import csv
from itertools import groupby
import json
from pathlib import Path
import math
from dynamic_grasp_toolkit import Pose
from .types import ObjectObservation, ObservationFrame


def load_case(case_dir):
    case_dir = Path(case_dir)
    meta_path = case_dir/'metadata.json'
    if not meta_path.exists():
        meta_path = case_dir/'live_scene_config.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8-sig'))
    workspace_path = (case_dir/metadata.get('workspace_file','../robot_workspaces.json')).resolve()
    workspace = json.loads(workspace_path.read_text(encoding='utf-8-sig'))
    if 'layout' in workspace:
        metadata.setdefault('scene_layout', workspace['layout'])
    workspaces = workspace['robots']
    robots = metadata['robot_names']
    if set(robots)-set(workspaces):
        raise ValueError('Workspace data does not cover all robots')
    return metadata, {robot: workspaces[robot] for robot in robots}


def read_observations(case_dir, sample_hz, *, assume_upright=False):
    motion_path = Path(case_dir)/'motion.csv'
    if not motion_path.exists():
        motion_path = Path(case_dir)/'observed_motion.csv'
    with motion_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'frame','time_seconds','object','x','y','z','vx','vy','vz'}
        if required-set(reader.fieldnames or []):
            raise ValueError('motion.csv must contain frame/time/object/XYZ/velocity columns')
        has_orientation = {'qw','qx','qy','qz'} <= set(reader.fieldnames)
        if not has_orientation and not assume_upright:
            raise ValueError('Quaternion qw/qx/qy/qz is required for grasp orientation; explicitly use --assume-upright for position-only data')
        previous_frame = None
        for frame_id, group in groupby(reader, key=lambda row: int(row['frame'])):
            if frame_id < 0 or (previous_frame is not None and frame_id <= previous_frame):
                raise ValueError('CSV frames must be grouped in increasing order')
            previous_frame = frame_id
            now = frame_id/sample_hz
            objects, raw_times = {}, []
            for row in group:
                raw_time = float(row['time_seconds'])
                if not math.isfinite(raw_time) or abs(raw_time-now) > max(1e-4,.05/sample_hz):
                    raise ValueError('Recorded timestamps do not agree with the declared fixed frame clock')
                raw_times.append(raw_time)
                object_id = row['object']
                if object_id in objects:
                    raise ValueError('Duplicate object row in one frame')
                position = [float(row[k]) for k in ('x','y','z')]
                velocity = tuple(float(row[k]) for k in ('vx','vy','vz'))
                if not all(math.isfinite(v) for v in velocity):
                    raise ValueError('Velocity must be finite')
                quaternion = [float(row[k]) for k in ('qw','qx','qy','qz')] if has_orientation else [1.,0.,0.,0.]
                objects[object_id] = ObjectObservation(Pose(now,position,quaternion),velocity,
                    'measured_wxyz' if has_orientation else 'explicit_assumed_identity')
            yield ObservationFrame(frame_id,now,raw_times[0],objects)
