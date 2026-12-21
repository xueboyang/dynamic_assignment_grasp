"""Sample AR curves and retain EVERY contiguous coarse-reachable component."""
import math
import numpy as np
from .types import TimeWindow, PredictionSamples, ObjectPoseSequence


def is_reachable(position, workspace):
    lower, upper = workspace['target_region']
    center = workspace['object_center_sphere_center']
    return (all(lower[k] <= position[k] <= upper[k] for k in range(3))
            and sum((position[k]-center[k])**2 for k in range(3)) <= workspace['radius']**2)


def split_runs(times, mask):
    windows, start = [], None
    for index, reachable in enumerate(mask):
        if reachable and start is None:
            start = index
        if start is not None and (not reachable or index == len(mask)-1):
            end = index if reachable else index-1
            windows.append(TimeWindow(float(times[start]),float(times[end])))
            start = None
    return tuple(windows)


def predict_windows(forecasts, workspaces, hz, deadline, *, use_saved_grid=False):
    windows = {}
    samples = {}
    robots = list(workspaces)
    lower = np.array([workspaces[r]['target_region'][0] for r in robots])
    upper = np.array([workspaces[r]['target_region'][1] for r in robots])
    centers = np.array([workspaces[r]['object_center_sphere_center'] for r in robots])
    radius2 = np.array([workspaces[r]['radius']**2 for r in robots])
    for object_id, forecast in forecasts.items():
        if use_saved_grid:
            times = forecast.times
            samples[object_id] = forecast
        else:
            first = math.ceil(forecast.origin_time*hz-1e-6)
            last = math.floor(min(deadline,forecast.origin_time+forecast.horizon)*hz+1e-6)
            times = np.arange(first,last+1)/hz
            if isinstance(forecast, ObjectPoseSequence):
                samples[object_id] = forecast.subset(times)
            else:
                # Compatibility for standalone diagnostic/custom forecasts.
                position_query = getattr(forecast, 'predict_positions', None)
                positions = (position_query(times) if position_query is not None else
                             np.array([forecast.predict(float(time)).position for time in times]).reshape(-1, 3))
                samples[object_id] = PredictionSamples(times, positions, forecast)
        positions = samples[object_id].positions
        points = positions[:,None,:]
        mask = np.all((points >= lower)&(points <= upper),axis=2)&(np.sum((points-centers)**2,axis=2) <= radius2)
        for column, robot in enumerate(robots):
            segments = split_runs(times,mask[:,column])
            if segments:
                windows[object_id,robot] = segments
    return windows,samples


def feasible_windows(windows, ready, now, config):
    result = {}
    for (object_id,robot), segments in windows.items():
        kept = []
        for window in segments:
            lo = max(window.start,now,ready[robot]+config.grasp_offset)
            hi = min(window.end,config.deadline-config.task_duration+config.grasp_offset)
            if lo <= hi+1e-6:
                kept.append(TimeWindow(lo,hi))
        if kept:
            result[object_id,robot] = tuple(kept)
    return result
