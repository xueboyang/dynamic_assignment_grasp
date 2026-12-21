"""SDK-independent bridge and causal forecast scoring for a running simulator."""
from collections import defaultdict
import math
import numpy as np
from scipy.spatial.transform import Rotation
from dynamic_grasp_toolkit import Pose
from .types import ObservationFrame, ObjectObservation, PredictionSamples, ObjectPoseSequence


class ObservationSampler:
    def __init__(self, physics_dt, every_steps):
        if not math.isfinite(physics_dt) or physics_dt <= 0 or not isinstance(every_steps,int) or every_steps < 1:
            raise ValueError('Use positive physics dt and an integer observation stride')
        self.physics_dt,self.every_steps = physics_dt,every_steps
        self.sample_hz = 1./(physics_dt*every_steps)
        self.read_frames = 0

    def capture(self, scene, physics_step, time_origin):
        if physics_step % self.every_steps:
            return None
        actual_time = float(scene.world.current_time)
        raw_elapsed = actual_time-time_origin
        logical_time = physics_step*self.physics_dt
        if abs(raw_elapsed-logical_time) > max(1e-4,self.physics_dt*.05):
            raise ValueError(
                f'Physics clock mismatch at step {physics_step}: expected elapsed {logical_time:.9f}s, '
                f'observed {raw_elapsed:.9f}s (world time {actual_time:.9f}s, origin {time_origin:.9f}s)'
            )
        objects = {}
        for name in scene.objects:
            observed,velocity,_ = scene.motion(actual_time,name)
            objects[name] = ObjectObservation(Pose(logical_time,observed.position,observed.quaternion),
                tuple(float(v) for v in velocity),'live_physx_wxyz')
        self.read_frames += 1
        return ObservationFrame(physics_step//self.every_steps,logical_time,raw_elapsed,objects)


class CausalPredictionAudit:
    """Score a saved prediction only when its actual future frame arrives."""
    def __init__(self, sample_hz, include_orientation=True):
        self.sample_hz = sample_hz
        self.include_orientation = include_orientation
        self.pending = defaultdict(list)
        self.rows = []

    def receive_current(self, frame):
        for record in self.pending.pop(frame.frame,[]):
            actual = frame.objects.get(record['object_id'])
            if actual is None:
                continue
            position = record.pop('_position')
            quaternion = record.pop('_quaternion', None)
            record['position_error_m'] = float(np.linalg.norm(position-actual.pose.position))
            record['orientation_error_deg'] = None
            for prefix, xyz in [('prediction', position), ('actual', actual.pose.position)]:
                record.update({prefix+'_'+axis:float(v) for axis,v in zip('xyz', xyz)})
            if quaternion is not None:
                rotation = Rotation.from_quat(np.array(quaternion)[[1, 2, 3, 0]])
                record['orientation_error_deg'] = float(np.rad2deg((rotation*actual.pose.rotation.inv()).magnitude()))
                for prefix, values in [('prediction', quaternion), ('actual', actual.pose.quaternion)]:
                    record.update({prefix+'_q'+axis:float(v) for axis,v in zip('wxyz', values)})
            self.rows.append(record)

    def register(self, origin_frame, predictions):
        for object_id, samples in predictions.items():
            if isinstance(samples, ObjectPoseSequence):
                values = ((float(t), p, q if self.include_orientation else None)
                          for t, p, q in zip(samples.times, samples.positions, samples.quaternions))
            elif isinstance(samples, PredictionSamples):
                values = ((float(time), position,
                           samples.forecast.predict(float(time)).quaternion if self.include_orientation else None)
                          for time, position in zip(samples.times, samples.positions))
            else:
                values = ((pose.time, pose.position, pose.quaternion if self.include_orientation else None) for pose in samples)
            for time, position, quaternion in values:
                target = round(time*self.sample_hz)
                if target > origin_frame.frame:
                    record = dict(origin_time=origin_frame.time, target_time=time,
                        object_id=object_id, lead=time-origin_frame.time, _position=np.array(position, copy=True))
                    if quaternion is not None:
                        record['_quaternion'] = tuple(quaternion)
                    self.pending[target].append(record)

    def describe(self):
        if not self.rows:
            return dict(scored_predictions=0,pending_predictions=sum(map(len,self.pending.values())),
                orientation_scored_predictions=0,orientation_diagnostic_enabled=self.include_orientation,
                orientation_rmse_deg=None,orientation_p95_deg=None)
        p = np.array([row['position_error_m'] for row in self.rows])
        q = np.array([row['orientation_error_deg'] for row in self.rows if row['orientation_error_deg'] is not None])
        return dict(scored_predictions=len(self.rows),position_rmse_mm=float(np.sqrt(np.mean(p*p))*1000),
            orientation_rmse_deg=float(np.sqrt(np.mean(q*q))) if q.size else None,
            orientation_scored_predictions=len(q), orientation_diagnostic_enabled=self.include_orientation,
            position_p95_mm=float(np.quantile(p,.95)*1000),
            orientation_p95_deg=float(np.quantile(q,.95)) if q.size else None,
            pending_predictions=sum(map(len,self.pending.values())),
            scope='Overlapping online rolling forecasts until logical selection; not the earlier fixed four-block benchmark')
